"""Reuse the reference-only branch across edits while keeping the native DDIM trajectories.

The sampler overwrites both conditioning branches *before* each denoising step.
The only reads by the target are reference-only masked attention in steps 0..4,
then foreground K/V at layers 9..15. Cross-word gain applies to the edited branch
only. Keep these reference tensors in a bounded host LRU, independent of target masks.
"""

from collections import OrderedDict
import os
import torch
import torch.nn.functional as F

from repro.common import sha, require
from repro.ago import prompts
from repro.paired_fast import FastRenderer, Graph, _heads, _sdpa, gates
import repro.paired_fast as fast


class ReferenceCache:
    """A host-memory budget per GPU process. Eviction affects work, never source selection."""

    def __init__(self, gib):
        self.entries = OrderedDict()
        self.limit = int(gib * 2**30)
        self.bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key, build):
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][0]
        self.misses += 1
        frames = build()
        size = sum(t.numel() * t.element_size() for frame in frames for t in frame.values())
        while self.entries and self.bytes + size > self.limit:
            _, (_, old) = self.entries.popitem(last=False)
            self.bytes -= old
        if size <= self.limit:
            self.entries[key] = (frames, size)
            self.bytes += size
        return frames


def edited_cross(q, k, v, scale, gain):
    out = _sdpa(q, k, v, scale)
    # The last two elements are the positive edited branches.
    w = (q[4:].float() @ k[4:].transpose(-1, -2).float() * scale).softmax(-1)
    w = w * gain
    out[4:] = ((w / w.sum(-1, keepdim=True).clamp_min(1e-6)) @ v[4:].float()).to(out.dtype)
    return out


def edited_self(q, k, v, scale, early, t, gate, reference, keep):
    """[negative, positive] x [normal, target A, target B]. Never share target queries."""

    def source(x):
        return x[::3].repeat_interleave(2, dim=0)

    base = _sdpa(q[::3], k[::3], v[::3], scale)
    target = q.unflatten(0, (2, 3))[:, 1:].flatten(0, 1)
    bg = _sdpa(source(q) if early else target, source(k), source(v), scale, ~t.repeat(2, 1, 1, 1))
    if early:
        fg = reference.transpose(0, 1).flatten(0, 1)
    else:
        # Empty padding contributes exactly zero attention. Layout:
        # [item, visible position, K/V, CFG half, head, width].
        key, value = reference.permute(2, 3, 0, 4, 1, 5).flatten(1, 2)
        fg = _sdpa(target, key, value, scale / 0.7, keep.repeat(2, 1, 1, 1))
    edited = torch.where(gate.repeat(2, 1, 1, 1), fg, bg)
    return torch.cat((base[:, None], edited.unflatten(0, (2, 2))), 1).flatten(0, 1)


class CachedRenderer(FastRenderer):
    def __init__(self, native, model, precision="fp16", graph=True):
        require(precision == "fp16", "Reference caching is validated for FP16 editing")
        super().__init__(native, model, precision, graph)
        self.features = ReferenceCache(float(os.environ.get("O2_REFERENCE_GIB", "10")))
        self.early = {}
        self.late = {}
        self.valid = {}
        # Each graph consumes its result before the next replay. The permanent
        # outputs are kept live, while scratch buffers share one stream and pool.
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.capture = None

    def _graph(self, fn, inputs):
        return Graph(fn, inputs, stream=self.stream, pool=self.pool)

    def _attention(self, mod):
        def forward(x, encoder_hidden_states=None, attention_mask=None, **kwargs):
            require(attention_mask is None, "Unsupported attention mask")
            cross = encoder_hidden_states is not None
            j = self.layer // 2
            self.layer += 1
            context = encoder_hidden_states if cross else x
            h = mod.heads
            q = _heads(mod.to_q(x), h)
            k = _heads(mod.to_k(context), h)
            v = _heads(mod.to_v(context), h)
            n = q.shape[-2]
            early = self.phase == "early"
            if self.capture is not None:
                if not cross:
                    if early:
                        fg = _sdpa(q, k, v, mod.scale, self.ref_masks[n][0].expand(2, 1, 1, n))
                        self.capture[j] = fg.contiguous()
                    elif j >= 9:
                        idx = self.ref_indices[n]
                        self.capture[j] = (
                            torch.stack([k.index_select(2, idx), v.index_select(2, idx)])
                            .permute(3, 0, 1, 2, 4)
                            .contiguous()
                        )
                y = _sdpa(q, k, v, mod.scale)
            elif cross and self.phase == "gain":
                y = edited_cross(q, k, v, mod.scale, self.context[n][4])
            elif not cross and (early or j >= 9):
                t = self.context[n][2]
                gate = t.transpose(-1, -2) if early else self.context[n][3]
                cap = n // self.divisor
                ref = self.early[j] if early else self.late[j][:, :cap]
                keep = None if early else self.valid[n][:, :, :, :cap]
                y = edited_self(q, k, v, mod.scale, early, t, gate, ref, keep)
            else:
                y = _sdpa(q, k, v, mod.scale)
            return mod.to_out[0](y.transpose(1, 2).flatten(2))

        return forward

    def _extract(self, history, mr, text):
        self.ref_masks = gates(mr, mr, torch.ones((1, 77), device="cuda"))
        self.ref_indices = {n: torch.where(v[1].flatten())[0] for n, v in self.ref_masks.items()}
        require(all(len(t) > 0 for t in self.ref_indices.values()), "Empty pooled reference")
        frames = []
        for i, t in enumerate(self.gpu_t):
            self.phase = "early" if i < 5 else "late"
            self.capture = {}
            self.layer = 0
            x = (
                history[-1 - i]
                .expand(2, -1, -1, -1)
                .to(dtype=self.dtype, memory_format=torch.channels_last)
            )
            self.unet(x, t, encoder_hidden_states=text)
            expected = range(16) if i < 5 else range(9, 16)
            require(
                self.layer == 32 and list(self.capture) == list(expected), "Unrecognized SD structure"
            )
            frame = {}
            for j, tensor in self.capture.items():
                if i < 5 and j not in self.early:
                    self.early[j] = torch.empty((2, *tensor.shape), device="cuda", dtype=self.dtype)
                elif i >= 5 and j not in self.late:
                    n = self.early[j].shape[-2]
                    self.late[j] = torch.zeros(
                        (2, n, *tensor.shape[1:]), device="cuda", dtype=self.dtype
                    )
                    if n not in self.valid:
                        self.valid[n] = torch.zeros((2, 1, 1, n), device="cuda", dtype=torch.bool)
                frame[j] = tensor.to("cpu", non_blocking=True)
            frames.append(frame)
        torch.cuda.synchronize()
        self.capture = None
        return frames

    def _prepare(self, refs):
        small = True
        for i, frames in enumerate(refs):
            for j, tensor in frames[5].items():
                n = self.late[j].shape[1]
                size = tensor.shape[0]
                small = small and size <= n // 4
                self.valid[n][i].copy_(torch.arange(n, device="cuda") < size)
        self.divisor = 4 if small else 1

    def _stage(self, refs, i):
        for m, frames in enumerate(refs):
            for j, value in frames[i].items():
                dst = self.early[j][m] if i < 5 else self.late[j][m, : len(value)]
                dst.copy_(value, non_blocking=True)

    def predict(self, phase, x, t, text, ctx):
        key = phase, 1 if phase == "early" else self.divisor

        def run(x, t, text, *blocks):
            self.context = {n: blocks[5 * i : 5 * i + 5] for i, n in enumerate(ctx)}
            self.phase = phase
            self.layer = 0
            z = self.unet(x, t, encoder_hidden_states=text).sample
            require(self.layer == 32, "Expected 32 attention layers")
            return z.reshape(2, 3, *z.shape[1:])[:, 1:].float()

        args = (x, t, text, *(v for b in ctx.values() for v in b))
        if self.graph and key not in self.calls:
            self.calls[key] = self._graph(run, args)
        return self.calls[key](*args) if self.graph else run(*args)

    @torch.no_grad()
    def batch(self, items):
        require(len(items) == 2, "A paired batch requires two targets")
        p, d, _, base, *_ = items[0]
        u, c, e, ids = self.text(p, d)
        normal = self.inversion(base, items[0][-1]["base"])[1]
        refs, embs, masks = [], [], []
        for product, defect, ref, photo, gt, target, emb, checks in items:
            require(
                (product, defect, photo, checks["base"]) == (p, d, base, items[0][-1]["base"]),
                "Unpaired source",
            )
            require(sha(gt) == checks["ref_mask"] and sha(target) == checks["mask"], "Changed mask")

            def reference():
                return self._extract(
                    self.inversion(ref, checks["ref"])[1],
                    self.native.load_mask_binary(gt, "cuda")[None, None],
                    torch.stack([u[1], c[1]]).to(self.dtype),
                )

            refs.append(self.features.get((p, d, checks["ref"], checks["ref_mask"]), reference))
            masks.append(self.native.load_mask_binary(target, "cuda"))
            embs.append(emb.to(c))
        self._prepare(refs)
        text = torch.cat([u, c[:1], *embs]).to(self.dtype)
        mt = torch.stack(masks)[:, None]
        ctx = gates(mt, mt, e[None].expand(2, -1))
        blend = F.interpolate(mt, (64, 64), mode="nearest")
        z = normal[-1].expand(2, -1, -1, -1)
        for i, t in enumerate(self.ts):
            self._stage(refs, i)
            bg = normal[-1 - i]
            x = (
                torch.cat([bg, z])
                .repeat(2, 1, 1, 1)
                .to(dtype=self.dtype, memory_format=torch.channels_last)
            )
            phase = "early" if i < 5 else "gain" if 20 <= i < 40 else "late"
            uncond, cond = self.predict(phase, x, self.gpu_t[i], text, ctx)
            z = self.pipe.step(uncond + 7.5 * (cond - uncond), t, z)[0]
            z = (1 - blend) * bg + blend * z
        y = self.pipe.latent2image(z, return_type="pt")
        require(y.shape == (2, 3, 512, 512) and torch.isfinite(y).all().item(), "Invalid pixels")
        return [
            (
                y[i],
                dict(
                    text=prompts(p, d),
                    dae_tokens=ids,
                    steps=50,
                    guidance=7.5,
                    attention_layers=32,
                    attention_steps=50,
                    literal=True,
                    ago=True,
                    engine="cache-fp16",
                    batch=2,
                    fast_sha=sha(fast.__file__),
                    cache_sha=sha(__file__),
                    hits=self.features.hits,
                    misses=self.features.misses,
                    host_cache_mib=self.features.bytes // 2**20,
                ),
            )
            for i in range(2)
        ]
