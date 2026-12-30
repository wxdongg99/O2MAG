"""Fit the released AGO loss once per training reference, without updating SD."""

import time
from pathlib import Path

from repro.common import ROOT, atomic, checked_plan, dump, fix_seed, ident, lease, read, require, sha

NEGATIVE = (
    "intact shell, smooth surface, pristine, flawless, clean, "
    "no crack, no cut, no scratch, no squeeze, perfect condition"
)
STEPS = 500
LR = 0.003


def prompts(product, defect):
    text = f"a photo of a {product} with a {defect.replace('_', ' ')}"
    return [text, f"a photo of a {product}", text]


def refs(plan):
    return sorted({(r["product"], r["defect"], r["ref"]) for r in plan["tasks"]})


def model_id(model):
    keys = [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "unet/config.json",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    return ident({key: sha(Path(model) / key) for key in keys})


def spec(plan, product, defect, ref, weights):
    name = ref + ".png"
    require(name in plan["roster"][product][defect]["support"], "Reference not in support")
    return dict(
        product=product,
        defect=defect,
        reference=name,
        photo=plan["real"][f"{product}/test/{defect}/{name}"],
        instruction=prompts(product, defect)[2],
        negative=NEGATIVE,
        seed=int(ident([plan["seed"], product, defect, ref])[:8], 16),
        steps=STEPS,
        lr=LR,
        sd=weights,
        source=sha(ROOT / "triag/prompt_optimize.py"),
        runner=sha(__file__),
    )


def bank_path(run, p, d, r):
    return run / "bank" / p / d / (r + ".safetensors")


def cached(path, config):
    ok = path.with_suffix(".json")
    if not ok.exists():
        return False
    rec = read(ok)
    require(
        rec["config"] == config and len(rec["loss"]) == config["steps"] and sha(path) == rec["sha"],
        f"Invalid AGO cache {path}",
    )
    return True


def create_model(model, device):
    from triag.prompt_optimize import StableDiffusion

    class CachedPosterior(StableDiffusion):
        # A frozen VAE sees the same input on all 500 steps. Keep its distribution,
        # not its samples. The original sampler is called again on every step.
        posterior = None

        def encode_imgs(self, imgs):
            if self.posterior is None:
                self.posterior = self.vae.encode(2 * imgs - 1).latent_dist
            return self.posterior.sample() * self.vae.config.scaling_factor

    return (
        CachedPosterior(device=device, model_path=str(model), fp16=False).requires_grad_(False).eval()
    )


def fit(net, photo, config, path):
    import torch
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor
    from safetensors.torch import save_file

    require(sha(photo) == config["photo"], photo)
    fix_seed(config["seed"])
    t0 = time.monotonic()
    with Image.open(photo) as im:
        x = pil_to_tensor(im.convert("RGB").resize((512, 512))).half() / 255.0
    x = x.to(net.device).unsqueeze(0)
    net.posterior = None
    net.get_text_embeds([config["instruction"]], [config["negative"]])
    pos = net.embeddings["pos"].requires_grad_(True)
    require(
        pos.shape == (1, 77, 768) and not any(p.requires_grad for p in net.parameters()),
        "Unexpected trainable weights",
    )
    base = pos.detach().clone()
    optim = torch.optim.Adam([pos], lr=config["lr"])
    history = []
    for i in range(1, config["steps"] + 1):
        optim.zero_grad(set_to_none=True)
        loss = net.train_step(x)
        require(torch.isfinite(loss).item(), f"Nonfinite loss at {i}")
        loss.backward()
        optim.step()
        history.append(float(loss.detach()))
        if i == 1 or i % 100 == 0:
            print(
                time.strftime("%T"),
                "AGO",
                config["product"],
                config["defect"],
                photo.stem,
                i,
                f"loss={history[-1]:.6g} wall={time.monotonic() - t0:.1f}s",
                flush=True,
            )
    emb = net.get_embedding().cpu().contiguous()
    displacement = float((pos.detach() - base).norm())
    require(torch.isfinite(emb).all().item() and displacement > 0, "Invalid fitted text")
    with atomic(path) as tmp:
        save_file({"embed": emb}, str(tmp))
    dump(
        path.with_suffix(".json"),
        dict(
            config=config,
            loss=history,
            change=displacement,
            sha=sha(path),
            seconds=time.monotonic() - t0,
            torch=str(torch.__version__),
            device=str(net.device),
            peak_mib=torch.cuda.max_memory_allocated() // 2**20 if x.is_cuda else 0,
        ),
    )


def optimize(args):
    plan = checked_plan(args.run)
    weights = model_id(args.model)
    net = None
    work = refs(plan)
    if args.ref:
        work = [job for job in work if "/".join(job) == args.ref]
        require(len(work) == 1, "Missing requested training reference")
    for p, d, r in work:
        path = bank_path(args.run, p, d, r)
        with lease(path.with_suffix(".lock")) as own:
            if not own:
                continue
            cfg = spec(plan, p, d, r, weights)
            if cached(path, cfg):
                continue
            if net is None:
                net = create_model(args.model, args.device)
            fit(net, args.mvtec / p / "test" / d / (r + ".png"), cfg, path)
    print("AGO worker finished", flush=True)
