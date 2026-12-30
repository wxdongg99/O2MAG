"""Reuse the original inversion, three-branch sampler, attention editor and masks."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import shutil
import time

import torch
from safetensors.torch import load_file
from diffusers import DDIMScheduler

from edit_anomaly_moregpu_fewshot import load_image_512, load_mask_binary, save_output_image
from triag.diffuser_utils import LocalBlend, McaPipeline_Replace
from triag.mca_p2p import McaControlReplace
from triag.mca_utils import regiter_attention_editor_diffusers
from triag.ptp_utils import get_equalizer
from repro.ago import NEGATIVE, bank_path, cached, model_id, prompts, spec
from repro.common import ROOT, atomic, checked_plan, dump, ident, lease, read, require, sha

STEPS = 50
GUIDANCE = 7.5


def equalizer(text, defect, tokenizer, literal=False):
    """Batch code looks for broken_large in 'broken large'. Also support its literal behavior."""
    words = (defect,) if literal else tuple(defect.split("_"))
    eq = get_equalizer(text, words, (100,), tokenizer)
    if not literal:
        require(bool((eq > 1).any()), f"DAE did not select any tokens in {text}")
    return eq


@contextmanager
def editor_scope(pipe, controller):
    # The upstream patch replaces forward on each instance. Never use that
    # patch for subsequent DDIM inversions, even if a sample fails.
    modules = [m for m in pipe.unet.modules() if m.__class__.__name__ == "Attention"]
    saved = [m.__dict__.get("forward") for m in modules]
    try:
        regiter_attention_editor_diffusers(pipe, controller, defer_self=True)
        require(len(modules) == controller.num_att_layers == 32, "Unexpected SD 1.5 attention layout")
        yield
    finally:
        for module, method in zip(modules, saved):
            if method is None:
                module.__dict__.pop("forward", None)
            else:
                module.forward = method


class Renderer:
    def __init__(self, model, device):
        self.device = torch.device(device)
        scheduler = DDIMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
        )
        self.pipe = McaPipeline_Replace.from_pretrained(
            str(model), scheduler=scheduler, local_files_only=True, torch_dtype=torch.float32
        ).to(self.device)
        self.pipe.enable_vae_slicing()
        self.inversion = lru_cache(maxsize=40)(self._invert)

    def _invert(self, src, expected):
        require(sha(src) == expected, src)
        return self.pipe.invert(
            load_image_512(str(src), self.device),
            "",
            guidance_scale=GUIDANCE,
            num_inference_steps=STEPS,
            return_intermediates=True,
        )

    @torch.no_grad()
    def draw(self, p, d, ref, base, ref_mask, target, embedding, hashes, literal=False):
        prompt = prompts(p, d)
        require(
            embedding is None
            or (tuple(embedding.shape) == (1, 77, 768) and torch.isfinite(embedding).all().item()),
            "Bad AGO tensor",
        )
        if embedding is not None:
            embedding = embedding.to(self.device, dtype=torch.float32)
        ref_latents = self.inversion(ref, hashes["ref"])[1]
        src_code, src_latents = self.inversion(base, hashes["base"])
        require(sha(ref_mask) == hashes["ref_mask"] and sha(target) == hashes["mask"], "Mask changed")
        m0 = load_mask_binary(ref_mask, self.device)
        m1 = load_mask_binary(target, self.device)
        require(0 < m0.sum() < m0.numel() and 0 < m1.sum() < m1.numel(), "Degenerate mask")
        eq = equalizer(prompt[2], d, self.pipe.tokenizer, literal=literal).to(self.device)
        editor = McaControlReplace(
            prompt,
            self.pipe.tokenizer,
            [0, 1, 2, 3],
            self_replace_steps=0.1,
            cross_replace_steps=(0.4, 0.8),
            equalizer=eq,
            start_step=4,
            end_step=STEPS,
            start_layer=9,
            end_layer=16,
            mask_s=m0,
            mask_t=m1,
        )
        with editor_scope(self.pipe, editor):
            result = self.pipe(
                prompt,
                latents=src_code.expand(3, -1, -1, -1),
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                ref_intermediate_latents=[ref_latents, src_latents],
                lbl=LocalBlend(m1),
                neg_prompt=NEGATIVE,
                mask_r=m0,
                mask_t=m1,
                opt_embeddings=embedding,
                output_type="pt",
            )
        require(editor.cur_step == STEPS and editor.cur_att_layer == 0, "Incomplete attention schedule")
        require(result.shape == (3, 3, 512, 512) and torch.isfinite(result).all().item(), "Bad pixels")
        return result[-1], dict(
            text=prompt,
            dae_tokens=torch.where(eq[0] > 1)[0].tolist(),
            steps=STEPS,
            guidance=GUIDANCE,
            attention_layers=editor.num_att_layers,
            attention_steps=editor.cur_step,
            literal=literal,
            ago=embedding is not None,
            inversion_cache=self.inversion.cache_info()._asdict(),
        )


def demo(args):
    """Use the actual reference that belongs to embed_bank/mvtec/hazelnut/crack/000.pt."""
    p, d = "hazelnut", "crack"
    bank = ROOT / "embed_bank/mvtec/hazelnut/crack/000.pt"
    source = [
        ROOT / k
        for k in ("data/anomaly/000.png", "data/000.png", "data/anomaly/000_mask.png", "data/0.jpg")
    ]
    fingerprints = dict(zip(("ref", "base", "ref_mask", "mask"), map(sha, source)))
    emb = torch.load(bank, map_location="cpu", weights_only=True)["embed"]
    dest = args.run
    require(not dest.exists(), f"Output exists: {dest}")
    r = Renderer(args.model, args.device)
    y, rec = r.draw(p, d, *source, emb, fingerprints)
    dest.mkdir(parents=True, exist_ok=False)
    save_output_image(y, dest / "image.png")
    for path, name in zip(
        source, ["reference.png", "background.png", "reference_mask.png", "mask.jpg"]
    ):
        shutil.copyfile(path, dest / name)
    dump(
        dest / "receipt.json",
        dict(
            **rec,
            image=sha(dest / "image.png"),
            weights=model_id(args.model),
            embedding=sha(bank),
            inputs=fingerprints,
            device=str(r.device),
            torch=str(torch.__version__),
        ),
    )
    print(dest / "image.png", flush=True)


def artifacts(run, entry):
    folder = Path(run) / "generated" / entry["product"] / entry["defect"]
    i = entry["index"]
    return (
        folder / "image" / f"{i:03d}_{entry['ref']}_triag.png",
        folder / "mask" / f"{i}.jpg",
        Path(run) / "receipts" / (entry["key"] + ".json"),
    )


def image_spec(plan, entry, model_hash, emb, variant):
    return dict(
        task=ident(entry),
        sd=model_hash,
        embedding=sha(emb) if emb else None,
        variant=variant,
        run_id=ident(plan["roster"]),
        runner=sha(__file__),
        engine={
            p.name: sha(p)
            for p in [ROOT / "edit_anomaly_moregpu_fewshot.py", *sorted((ROOT / "triag").glob("*.py"))]
        },
    )


def verified(image, mask, receipt, expected):
    if not receipt.exists():
        return False
    rec = read(receipt)
    require(
        expected == rec["spec"] and rec["image"] == sha(image) and rec["mask"] == sha(mask), receipt
    )
    return True


def render(args):
    plan = checked_plan(args.run)
    model = model_id(args.model)
    variant = args.variant
    dest = args.run if variant == "full" else args.run / "controls" / variant
    engine = None
    work = sorted(plan["tasks"], key=lambda r: (r["product"], r["index"], r["defect"]))
    if args.key is not None:
        work = [r for r in work if r["key"] == args.key]
        require(len(work) == 1, "Unknown key")
    if args.product is not None:
        work = [r for r in work if r["product"] == args.product]
        require(work, "Unknown product")
    for t in work:
        p, d, r = t["product"], t["defect"], t["ref"]
        image, mask, receipt = artifacts(dest, t)
        with lease(receipt.with_suffix(".lock")) as own:
            if not own:
                continue
            path = bank_path(args.run, p, d, r)
            cfg = spec(plan, p, d, r, model)
            if variant != "no-ago":
                if not cached(path, cfg):
                    require(args.ready_only, f"Missing AGO {path}. Run ago first.")
                    continue
            else:
                path = None
            expected = image_spec(plan, t, model, path, variant)
            if verified(image, mask, receipt, expected):
                continue
            if engine is None:
                engine = Renderer(args.model, args.device)
            start = time.monotonic()
            ref = args.mvtec / p / "test" / d / (r + ".png")
            ref_mask = args.mvtec / p / "ground_truth" / d / (r + "_mask.png")
            origin = args.run / t["target"]
            fp = dict(
                ref=cfg["photo"],
                base=t["normal_sha"],
                mask=t["target_sha"],
                ref_mask=plan["real"][f"{p}/ground_truth/{d}/{r}_mask.png"],
            )
            embedding = None if path is None else load_file(str(path))["embed"]
            y, rec = engine.draw(
                p,
                d,
                ref,
                args.run / t["normal"],
                ref_mask,
                origin,
                embedding,
                fp,
                literal=variant == "literal",
            )
            with atomic(image) as tmp:
                save_output_image(y, tmp)
            with atomic(mask) as tmp:
                shutil.copyfile(origin, tmp)
            require(sha(mask) == t["target_sha"], "Altered target")
            seconds = time.monotonic() - start
            dump(
                receipt,
                dict(
                    spec=expected,
                    key=t["key"],
                    image=sha(image),
                    mask=sha(mask),
                    inputs=fp,
                    seconds=seconds,
                    torch=str(torch.__version__),
                    device=str(engine.device),
                    gpu=torch.cuda.get_device_name() if engine.device.type == "cuda" else None,
                    peak_mib=torch.cuda.max_memory_allocated() // 2**20 if y.is_cuda else 0,
                    **rec,
                ),
            )
            print(time.strftime("%T"), "accepted", t["key"], round(seconds, 2), flush=True)
    print("Rendering worker finished", flush=True)
