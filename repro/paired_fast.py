"""SD 1.5 O2MAG inference with fused attention and replayable, static-shape CUDA graphs.

Only the U-Net used for editing can use lower precision. Keep the original CLIP,
DDIM inversion, DDIM updates, final local blend and VAE decoding in FP32.
"""

from copy import deepcopy
from functools import lru_cache
import torch
import torch.nn.functional as F
from repro.common import require, sha
from repro.ago import NEGATIVE, prompts


def _heads(x, h):
    return x.unflatten(-1, (h, -1)).transpose(1, 2)


def _sdpa(q, k, v, scale, keep=None):
    if keep is None:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    # The released code adds finfo.min before softmax, giving a uniform
    # distribution for a fully masked row at a coarse spatial resolution.
    valid = keep.any(-1, keepdim=True)
    allow = keep | ~valid
    bias = torch.zeros_like(keep, dtype=q.dtype).masked_fill_(~allow, -torch.inf)
    if (
        q.is_cuda
        and q.dtype == torch.float16
        and torch.__version__.split("+")[0] == "2.1.2"
        and k.shape[-2] % 8 == 0
    ):
        # PyTorch 2.1.2 SDPA materializes a 4 x 8 x 4096 x 4096 bias for the
        # fused memory-efficient backend. Its underlying ATen operator also
        # accepts zero-stride views. Keep this optimization pinned to that ABI.
        mask = bias.expand(q.shape[0], q.shape[1], q.shape[2], k.shape[2])
        result = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, mask, False, 0.0, False, scale=scale
        )[0]
    else:
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=scale)
    return torch.where(valid, result, v.mean(dim=-2, keepdim=True))


def self_attention(q, k, v, scale, early, source, target, gate):
    """CFG-major, then triplets [normal, reference, edited]. Shape [6B,H,N,D]."""
    h, n, c = q.shape[1:]
    q, k, v = [x.reshape(2, -1, 3, h, n, c) for x in (q, k, v)]
    # The source and reference branches have no dependence on the edited branch.
    ref = _sdpa(
        q[:, :, :2].reshape(-1, h, n, c),
        k[:, :, :2].reshape(-1, h, n, c),
        v[:, :, :2].reshape(-1, h, n, c),
        scale,
    )
    ref = ref.reshape(2, -1, 2, h, n, c)

    def take(x, i):
        return x[:, :, i].flatten(0, 1)

    # reference mask contributes a constant 1+log(1.1) on every allowed
    # key. Subtracting a common logit changes neither softmax nor its support.
    fg = _sdpa(
        take(q, 1 if early else 2),
        take(k, 1),
        take(v, 1),
        scale if early else scale / 0.7,
        source.repeat(2, 1, 1, 1),
    )
    bg = _sdpa(take(q, 0 if early else 2), take(k, 0), take(v, 0), scale, ~target.repeat(2, 1, 1, 1))
    out = torch.where(gate.repeat(2, 1, 1, 1), fg, bg)
    return torch.cat([ref, out.reshape(2, -1, 1, h, n, c)], 2).reshape(-1, h, n, c)


def cross_attention(q, k, v, scale, gain):
    """Only the positive CFG target receives masked word gain and renormalization."""
    h, n, c = q.shape[1:]
    pos = slice(3 * gain.shape[0] + 2, None, 3)
    out = _sdpa(q, k, v, scale)
    w = (q[pos].float() @ k[pos].transpose(-1, -2).float() * scale).softmax(-1)
    w = w * gain
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
    out[pos] = (w @ v[pos].float()).to(out.dtype)
    return out


def gates(src, tgt, eq):
    states = {}
    for side in (64, 32, 16, 8):

        def nearest(x):
            return F.interpolate(x, size=(side, side), mode="nearest").flatten(2)[:, :, None, :].bool()

        def pooled(x):
            return F.adaptive_max_pool2d(x, (side, side)).flatten(2)[:, :, None, :].bool()

        t = nearest(tgt)
        states[side * side] = (
            nearest(src),
            pooled(src),
            t,
            pooled(tgt).transpose(-1, -2),
            1 + t.transpose(-1, -2).float() * (eq[:, None, None, :] - 1),
        )
    return states


class Graph:
    """Capture one U-Net call, not a whole denoising trajectory."""

    def __init__(self, call, inputs, *, stream=None, pool=None):
        self.inputs = [x.contiguous().clone() for x in inputs]
        stream = stream if stream is not None else torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                call(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, pool=pool):
            self.y = call(*self.inputs)

    def __call__(self, *args):
        for a, b in zip(self.inputs, args, strict=True):
            require(a.shape == b.shape, "CUDA graph batch size changed")
            a.copy_(b)
        self.graph.replay()
        return self.y


class FastRenderer:
    def __init__(self, native, model, precision="fp16", graph=True):
        self.original = native.Renderer(model, "cuda:0")
        self.pipe = self.original.pipe
        self.native = native
        self.pipe.safety_checker = None
        self.inversion = self.original.inversion
        self.precision = precision
        self.dtype = {"fp16": torch.float16, "fp32": torch.float32}[precision]
        self.unet = (
            deepcopy(self.pipe.unet).to(dtype=self.dtype, memory_format=torch.channels_last).eval()
        )
        torch.cuda.empty_cache()
        self.graph = graph
        self.calls = {}
        self.phase = None
        self.context = None
        for mod in self.unet.modules():
            if type(mod).__name__ == "Attention":
                mod.forward = self._attention(mod)
        self.pipe.scheduler.set_timesteps(50)
        self.ts = self.pipe.scheduler.timesteps
        self.gpu_t = self.ts.to("cuda")
        self.layer = 0

    def _attention(self, mod):
        def forward(x, encoder_hidden_states=None, attention_mask=None, **kwargs):
            require(attention_mask is None, "Unexpected input attention mask")
            cross = encoder_hidden_states is not None
            j = self.layer // 2
            self.layer += 1
            ctx = encoder_hidden_states if cross else x
            h = mod.heads
            q = _heads(mod.to_q(x), h)
            k = _heads(mod.to_k(ctx), h)
            v = _heads(mod.to_v(ctx), h)
            s, sp, t, tp, g = self.context[q.shape[-2]]
            if cross and self.phase == "gain":
                y = cross_attention(q, k, v, mod.scale, g)
            elif not cross and (self.phase == "early" or 9 <= j < 16):
                early = self.phase == "early"
                y = self_attention(
                    q,
                    k,
                    v,
                    mod.scale,
                    early,
                    s if early else sp,
                    t,
                    t.transpose(-1, -2) if early else tp,
                )
            else:
                y = _sdpa(q, k, v, mod.scale)
            return mod.to_out[0](y.transpose(1, 2).flatten(2))

        return forward

    @lru_cache(200)
    def text(self, p, d):
        prompt = prompts(p, d)
        tokenizer = self.pipe.tokenizer

        def run(txt):
            ids = tokenizer(txt, padding="max_length", max_length=77, return_tensors="pt").input_ids
            return self.pipe.text_encoder(ids.cuda())[0]

        eq = self.native.equalizer(prompt[2], d, tokenizer, literal=True)[0].float().cuda()
        return run([NEGATIVE] * 3), run(prompt), eq, torch.where(eq > 1)[0].tolist()

    def predict(self, phase, x, t, text, ctx):
        key = phase, x.shape[0]

        def run(x, t, text, *blocks):
            self.context = {n: blocks[5 * i : 5 * i + 5] for i, n in enumerate(ctx)}
            self.layer = 0
            self.phase = phase
            z = self.unet(x, t, encoder_hidden_states=text).sample
            require(self.layer == 32, "Expected 32 attention layers")
            return z.reshape(2, -1, 3, *z.shape[1:])[:, :, 2].float()

        args = (x, t, text, *(v for b in ctx.values() for v in b))
        if self.graph and key not in self.calls:
            self.calls[key] = Graph(run, args)
        return self.calls[key](*args) if self.graph else run(*args)

    @torch.no_grad()
    def batch(self, items):
        source, normal, mask_r, mask_t, neg, pos, eq = [], [], [], [], [], [], []
        wordids = []
        for p, d, ref, base, ref_mask, target, embedding, hashes in items:
            require(
                sha(ref_mask) == hashes["ref_mask"] and sha(target) == hashes["mask"], "Mask mismatch"
            )
            source.append(self.inversion(ref, hashes["ref"])[1])
            normal.append(self.inversion(base, hashes["base"])[1])
            mask_r.append(self.native.load_mask_binary(ref_mask, "cuda"))
            mask_t.append(self.native.load_mask_binary(target, "cuda"))
            u, c, e, ids = self.text(p, d)
            neg.append(u)
            pos.append(torch.cat([c[:2], embedding.to(c)]))
            eq.append(e)
            wordids.append(ids)
        text = torch.cat(neg + pos, dim=0).to(self.dtype)
        mr, mt = (torch.stack(xs)[:, None] for xs in (mask_r, mask_t))
        ctx = gates(mr, mt, torch.stack(eq))
        blend = F.interpolate(mt, (64, 64), mode="nearest")
        z = torch.cat([t[-1] for t in normal])
        for i, time in enumerate(self.ts):
            base = torch.cat([t[-1 - i] for t in normal])
            ref = torch.cat([t[-1 - i] for t in source])
            x = (
                torch.stack((base, ref, z), dim=1)
                .flatten(0, 1)
                .repeat(2, 1, 1, 1)
                .to(dtype=self.dtype, memory_format=torch.channels_last)
            )
            phase = "early" if i < 5 else "gain" if 20 <= i < 40 else "late"
            uncond, cond = self.predict(phase, x, self.gpu_t[i], text, ctx)
            z = self.pipe.step(uncond + 7.5 * (cond - uncond), time, z)[0]
            z = (1 - blend) * base + blend * z
        y = self.pipe.latent2image(z, return_type="pt")
        require(
            y.shape == (len(items), 3, 512, 512) and torch.isfinite(y).all().item(), "Invalid pixels"
        )
        return [
            (
                y[i],
                dict(
                    text=prompts(r[0], r[1]),
                    dae_tokens=wordids[i],
                    steps=50,
                    guidance=7.5,
                    attention_layers=32,
                    attention_steps=50,
                    literal=True,
                    ago=True,
                    engine="sdpa-" + self.precision,
                    batch=len(items),
                    fast_sha=sha(__file__),
                    inversion_cache=self.inversion.cache_info()._asdict(),
                ),
            )
            for i, r in enumerate(items)
        ]

    def draw(self, *args, literal):
        require(literal, "Only the literal label convention is supported")
        return self.batch([args])[0]
