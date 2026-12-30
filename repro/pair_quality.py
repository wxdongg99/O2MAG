"""RGB diagnostics. Use the published KID feature extractor, plus VGG IC-LPIPS on RGB, never masks."""

import argparse
from pathlib import Path
import runpy
import sys
import time

import numpy as np

from repro.author import snapshot
from repro.common import atomic, dump, fix_seed, ident, require, setup, sha
from repro.pair_audit import checked
from repro.pair_inputs import ARMS, COUNT
from repro.pair_render import outputs


def exhaustive_kid(real, synth):
    """The expectation over random subsets of the author's unbiased KID estimator, times 1000."""
    x = real.astype(np.float64)
    y = synth.astype(np.float64)
    require(len(x) > 1 and len(y) > 1 and x.shape[1] == y.shape[1], "Invalid KID pool")

    def kernel(a, b):
        return (1.0 + a @ b.T / a.shape[1]) ** 3

    def within(a):
        m = kernel(a, a)
        return (m.sum() - m.trace()) / (len(a) * (len(a) - 1))

    return float((within(x) + within(y) - 2 * kernel(x, y).mean()) * 1000)


def summarize(api, real, synth, dist, n, seed):
    from repro.quality import cluster_scores

    require(np.isfinite(dist).all() and len(dist) == n + COUNT, "Bad LPIPS matrix")
    require(
        np.allclose(dist, dist.T, atol=1e-7) and np.abs(dist.diagonal()).max() < 1e-8, "Pair ordering"
    )
    require(len(synth) == COUNT and len(real) > n > 0, "Support split")
    # Align the Monte Carlo indices for each method, regardless of feature extractor call order.
    fix_seed(seed)

    def kid(x):
        return float(
            api["calculate_kid"](x, synth, subsample_size=min(10, len(x)), num_subsets=50) * 1000
        )

    full, held = kid(real), kid(real[n:])
    fix_seed(seed)
    result = cluster_scores(dist, n)
    require(
        result["contributing_clusters"] > 0 and sum(result["clusters"]) == COUNT,
        "Empty cluster comparison",
    )
    nearest = n - 1 - np.argmin(dist[n:, :n][:, ::-1], axis=1)
    values = []
    for i in range(n):
        idx = np.flatnonzero(nearest == i) + n
        if len(idx) > 1:
            block = dist[np.ix_(idx, idx)]
            values.append(block[np.triu_indices(len(idx), 1)].mean())
    return dict(
        **result,
        kid_all=full,
        kid_heldout=held,
        exact_all=exhaustive_kid(real, synth),
        exact_heldout=exhaustive_kid(real[n:], synth),
        ic_all_pairs=float(np.mean(values)),
        mean_nearest=float(dist[n:, :n].min(axis=1).mean()),
    )


def documents(root, p, arm):
    file = root / "checks" / f"{p}-inputs.json"
    inputs = checked(file)
    groups = None
    if arm != "normal":
        record = checked(root / "checks" / f"{p}-generated.json")
        require(record["inputs"] == sha(file), "Unbound generation")
        groups = record["arms"][arm]
    return inputs, groups


def measure(args):
    import torch
    from repro.checks import pretrained
    from repro.quality import VGG_SHA, validate_lpips, pairwise_lpips

    setup()
    if args.device.startswith("cuda") and args.memory_mib:
        free, total = torch.cuda.mem_get_info()
        require(free > 2**20 * (args.memory_mib + 1000), "Not enough memory headroom")
        torch.cuda.set_per_process_memory_fraction(args.memory_mib * 2**20 / total)
    source = snapshot(args.upstream)
    script = source / "eval/compute-kid.py"
    out = args.run / "quality"
    out.mkdir(exist_ok=True)
    before = sys.argv
    sys.argv = [str(script), "--generated_path", str(out / "features")]
    try:
        api = runpy.run_path(str(script))
    finally:
        sys.argv = before
    fix_seed(args.seed)
    inception = pretrained("inception_v3_google-0cc3c7bd.pth")
    kid = api["InceptionV3FeatureExtractor"]().to(args.device).eval()
    lp = validate_lpips().LPIPS(net="vgg", version="0.1", verbose=False).to(args.device).eval()
    meta = dict(
        ic_lpips=VGG_SHA,
        vgg_tf32=False,
        inception=sha(inception),
        kid=sha(script),
        runner=sha(__file__),
        device=args.device,
        seed=args.seed,
    )

    def features(files):
        arr = api["get_activations"](files, kid, batch_size=8)
        require(arr.shape == (len(files), 2048) and np.isfinite(arr).all(), "KID coverage")
        return arr

    for p in args.products:
        for arm in args.arms:
            inputs, groups = documents(args.run, p, arm)
            for d, part in inputs["roster"].items():
                start = time.monotonic()
                file = out / p / arm / (d + ".json")
                data = file.with_suffix(".npz")
                config = dict(
                    meta,
                    product=p,
                    defect=d,
                    arm=arm,
                    inputs=ident(inputs),
                    generation=ident(groups[d]) if groups else None,
                )
                if file.exists():
                    old = checked(file)
                    require(old["config"] == config and sha(data) == old["features"], file)
                    print("Verified", file, flush=True)
                    continue
                n = len(part["support"])
                real = [args.mvtec / p / "test" / d / name for name in part["support"] + part["test"]]
                for path in real:
                    require(sha(path) == inputs["real"][str(path.relative_to(args.mvtec))], path)
                gen = []
                for i in range(COUNT):
                    if groups:
                        img = outputs(args.run, p, d, i, arm)[0]
                        sig = groups[d][i]["image"]
                    else:
                        img = args.run / "normal512" / p / f"{i:03d}.png"
                        sig = inputs["normal512"][i]
                    require(sha(img) == sig, img)
                    gen.append(img)
                print("Extracting", p, d, arm, flush=True)
                x, y = features(real), features(gen)
                # TF32 can move the single-pair VGG cross-check by > 1e-5 for different batches.
                # Keep the published Inception configuration and the strict direct LPIPS check.
                with torch.backends.cudnn.flags(
                    enabled=True, benchmark=False, deterministic=True, allow_tf32=False
                ):
                    dist = pairwise_lpips(lp, real[:n] + gen, args.device)
                scores = summarize(api, x, y, dist, n, args.seed)
                with atomic(data) as tmp:
                    np.savez(tmp, real=x, generated=y, distances=dist)
                result = dict(config=config, scores=scores, features=sha(data), n=n)
                dump(file, dict(result, fingerprint=ident(result)))
                print(p, d, arm, round(time.monotonic() - start, 2), "s", scores, flush=True)
                if args.device.startswith("cuda"):
                    print("peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "upstream", "mvtec"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--products", nargs="+", default=["bottle", "grid"])
    ap.add_argument("--arms", nargs="+", choices=("normal", *ARMS), default=["normal", *ARMS])
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--memory-mib", type=int)
    ap.add_argument("--device", default="cuda:0")
    measure(ap.parse_args())
