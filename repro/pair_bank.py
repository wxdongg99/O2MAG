"""One shared, seeded, native AGO bank for all mask sources. Never consult test photographs."""

from pathlib import Path
import argparse
import sys
import time

from repro.ago import model_id, NEGATIVE, prompts, STEPS, LR
from repro.author import snapshot
from repro.common import dump, fix_seed, ident, lease, read, require, setup, sha
from repro.data import split


def config(p, d, ref, mvtec, seed):
    photo = mvtec / p / "test" / d / (ref + ".png")
    return dict(
        product=p,
        defect=d,
        ref=ref,
        photo=sha(photo),
        mask=sha(mvtec / p / "ground_truth" / d / (ref + "_mask.png")),
        seed=int(ident([seed, p, d, ref])[:8], 16),
        steps=STEPS,
        lr=LR,
        prompt=prompts(p, d)[2],
        negative=NEGATIVE,
    )


def path_for(root, p, d, ref):
    return root / "bank" / p / d / (ref + ".pt")


def valid(path, cfg, model):
    rec = path.with_suffix(".json")
    if not rec.is_file():
        return False
    stamp = read(rec)
    require(stamp["config"] == cfg and stamp["model"] == model and stamp["sha"] == sha(path), rec)
    require(stamp["origin"] == "release" or len(stamp["loss"]) == STEPS, rec)
    return True


def fit(model, cfg, photo):
    import torch
    from edit_anomaly_moregpu_fewshot import load_image, pil_to_tensor

    fix_seed(cfg["seed"])
    model.get_text_embeds([cfg["prompt"]], [cfg["negative"]])
    model.requires_grad_(False)
    positive = model.embeddings["pos"].requires_grad_(True)
    opt = torch.optim.Adam([positive], lr=cfg["lr"])
    x = (
        (pil_to_tensor(load_image(str(photo)).resize((512, 512))).half() / 255.0)
        .to(model.device)
        .unsqueeze(0)
    )
    losses = []
    for i in range(cfg["steps"]):
        opt.zero_grad()
        loss = model.train_step(x.clone().detach())
        loss.backward(retain_graph=True)
        opt.step()
        losses.append(loss.item())
        if i % 100 == 99:
            print(
                time.strftime("%T"),
                cfg["product"],
                cfg["defect"],
                cfg["ref"],
                i + 1,
                losses[-1],
                flush=True,
            )
    require(all(p.grad is None for p in model.parameters()), "Unexpected backbone gradient")
    return positive, losses


def run(args):
    setup()
    upstream = snapshot(args.upstream)
    sys.path.insert(0, str(upstream))
    import torch
    import shutil
    import triag.prompt_optimize as original
    from triag.ptp_utils import MVTecBankSimple

    require(Path(original.__file__).resolve().is_relative_to(upstream), "Training module not pinned")
    model = model_id(args.model)
    device = torch.device("cuda:0")
    bank = MVTecBankSimple(str(args.run / "bank"))
    net = None
    for p, labels in split(args.mvtec, args.products).items():
        for d, row in labels.items():
            for name in row["support"]:
                ref = Path(name).stem
                path = path_for(args.run, p, d, ref)
                with lease(path.with_suffix(".lock")) as owns:
                    if not owns:
                        continue
                    cfg = config(p, d, ref, args.mvtec, args.seed)
                    if valid(path, cfg, model):
                        continue
                    start = time.monotonic()
                    supplied = upstream / "embed_bank/mvtec" / p / d / path.name
                    if supplied.is_file():
                        shutil.copyfile(supplied, path)
                        losses = []
                    else:
                        if net is None:
                            net = original.StableDiffusion(
                                device=device, model_path=str(args.model), fp16=False
                            )
                        photo = args.mvtec / p / "test" / d / name
                        tensor, losses = fit(net, cfg, photo)
                        bank.save(p, d, str(photo), tensor)
                    e = torch.load(path, map_location="cpu", weights_only=True)["embed"]
                    require(tuple(e.shape) == (1, 77, 768) and torch.isfinite(e).all().item(), path)
                    dump(
                        path.with_suffix(".json"),
                        dict(
                            config=cfg,
                            sha=sha(path),
                            model=model,
                            loss=losses,
                            origin="seeded-fit" if losses else "release",
                            gpu=torch.cuda.get_device_name(),
                            seconds=time.monotonic() - start,
                            ago=sha(original.__file__),
                            runner=sha(__file__),
                        ),
                    )
                    print("completed", p, d, ref, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "upstream", "mvtec", "run"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--products", nargs="+", default=["bottle", "grid"])
    ap.add_argument("--seed", type=int, default=2025)
    run(ap.parse_args())
