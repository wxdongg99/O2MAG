"""Released KID, VGG IC-LPIPS and paired RGB change diagnostics. No mask-only LPIPS."""

from itertools import combinations
from pathlib import Path
import runpy

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from repro import checks
from repro.common import ROOT, dump, fix_seed, require, sha

KID_SOURCE = ROOT / "eval/compute-kid.py"
VGG = "vgg16-397923af.pth"
VGG_SHA = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"


def validate_lpips():
    import lpips

    weights = Path(torch.hub.get_dir()) / "checkpoints" / VGG
    require(weights.is_file() and sha(weights) == VGG_SHA, f"Expected local VGG weights in {weights}")
    return lpips


def kid_scores(api, model, paths, support, images):
    real = api["get_activations"](paths, model, batch_size=8)
    gen = api["get_activations"](images, model, batch_size=8)
    require(
        real.shape == (len(paths), 2048) and gen.shape == (len(images), 2048), "Missing KID features"
    )

    def score(x):
        n = min(10, len(x), len(gen))
        if n < 2:
            return None
        return float(api["calculate_kid"](x, gen, subsample_size=n, num_subsets=50) * 1000)

    return dict(kid_all=score(real), kid_holdout=score(real[support:]))


@torch.inference_mode()
def pairwise_lpips(model, files, device):
    """Each RGB photo traverses VGG once. Check the Gram shortcut against direct LPIPS."""
    import lpips

    preprocess = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )

    def load(f):
        with Image.open(f) as im:
            return preprocess(im.convert("RGB"))

    imgs = torch.stack([load(f) for f in files])
    features = [[] for _ in range(model.L)]
    for pixels in imgs.split(4):
        acts = model.net(model.scaling_layer(pixels.to(device)))
        for layer, x in enumerate(acts):
            features[layer].append(lpips.normalize_tensor(x).cpu())
    pairwise = torch.zeros((len(files), len(files)), dtype=torch.float64)
    for trunk, lin in zip(features, model.lins):
        # spatial_average(lin((u-v)^2)) = <u,u>_w + <v,v>_w - 2<u,v>_w.
        weight = lin.model[-1].weight.detach().cpu().flatten()
        f = torch.cat(trunk)
        trunk.clear()
        gram = torch.zeros_like(pairwise)
        # Block over channels to keep the scratch memory independent of VGG width.
        for start in range(0, len(weight), 8):
            z = f[:, start : start + 8].to(device, dtype=torch.float64)
            w = weight[start : start + 8].to(device)[None, :, None, None]
            gram += ((z * w).flatten(1) @ z.flatten(1).T).double().cpu() / (z.shape[-2] * z.shape[-1])
        pairwise += gram.diag()[:, None] + gram.diag()[None, :] - 2 * gram
        del f
    check = model(imgs[:1].to(device), imgs[-1:].to(device)).item()
    require(
        abs(pairwise[0, -1].item() - check) < 1e-5,
        f"Fast vs direct LPIPS: {pairwise[0, -1].item()} vs {check}",
    )
    return pairwise.numpy()


def cluster_scores(distances, n_support):
    generated = distances[n_support:, n_support:]
    # Nearest training reference for each generated RGB image. Resolve exact ties to last index.
    which = n_support - 1 - np.argmin(distances[n_support:, :n_support][:, ::-1], axis=1)
    means, counts, pairs = [], [], 0
    for i in range(n_support):
        rows = np.flatnonzero(which == i)
        counts.append(len(rows))
        if len(rows) > 50:
            rows = np.random.choice(rows, 50, replace=False)
        if len(rows) < 2:
            continue
        vals = [generated[a, b] for a, b in combinations(rows, 2)]
        pairs += len(vals)
        means.append(float(np.mean(vals)))
    return dict(
        ic_lpips=float(np.mean(means)) if means else None,
        clusters=counts,
        contributing_clusters=len(means),
        within_pairs=pairs,
    )


def changes(run, row, image):
    from edit_anomaly_moregpu_fewshot import load_image_512, load_mask_binary

    src = load_image_512(str(run / row["normal"]), "cpu")
    base = ((src[0].permute(1, 2, 0) + 1) * 127.5).numpy()
    mask = load_mask_binary(run / row["target"], "cpu").numpy().astype(bool)
    with Image.open(image) as im:
        residual = np.abs(np.asarray(im.convert("RGB"), np.float32) - base).mean(axis=2)
    return dict(
        key=row["key"],
        mask_fraction=float(mask.mean()),
        inside=float(residual[mask].mean()),
        outside=float(residual[~mask].mean()),
    )


def measure(args):
    from repro.generate import artifacts

    plan, info = checks.verify(args)
    checks.pretrained("inception_v3_google-0cc3c7bd.pth")
    lpips = validate_lpips()
    fix_seed(plan["seed"])
    source = runpy.run_path(str(KID_SOURCE))
    kid = source["InceptionV3FeatureExtractor"]().to(args.device).eval()
    perceptual = lpips.LPIPS(net="vgg", version="0.1", verbose=False).to(args.device).eval()
    results = {}
    for p, group in plan["roster"].items():
        for d, part in group.items():
            rows = [r for r in plan["tasks"] if (r["product"], r["defect"]) == (p, d)]
            images = [artifacts(args.run, r)[0] for r in rows]
            real = [args.mvtec / p / "test" / d / file for file in part["support"] + part["test"]]
            k = len(part["support"])
            dist = pairwise_lpips(perceptual, real[:k] + images, args.device)
            scores = dict(**kid_scores(source, kid, real, k, images), **cluster_scores(dist, k))
            print(p, d, scores, flush=True)
            results[f"{p}/{d}"] = dict(
                **scores, per_image=[changes(args.run, r, image) for r, image in zip(rows, images)]
            )
    dump(
        args.run / "quality.json",
        dict(
            plan=sha(args.run / "plan.json"),
            generated=info["set_sha"],
            weights=VGG_SHA,
            runner=sha(__file__),
            kid=sha(KID_SOURCE),
            labels=results,
        ),
    )
