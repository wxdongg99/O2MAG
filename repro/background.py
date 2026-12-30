"""Optional negative control: score the paired normal inputs without anomaly generation."""

from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np

from repro import checks, quality
from repro.common import dump, fix_seed, read, require, sha
from repro.diagnostics import table
from repro.generate import artifacts


def normal_inputs(run, rows, out):
    from edit_anomaly_moregpu_fewshot import load_image_512, save_output_image

    paths = []
    for row in rows:
        dest = out / row["normal"]
        if not dest.exists():
            x = load_image_512(str(run / row["normal"]), "cpu")
            save_output_image((x + 1) * 0.5, dest)
        paths.append(dest)
    return paths


def measure(args):
    plan, info = checks.verify(args)
    original = read(args.run / "quality.json")
    require(
        original["plan"] == sha(args.run / "plan.json")
        and original["generated"] == info["set_sha"]
        and original["runner"] == sha(quality.__file__)
        and original["kid"] == sha(quality.KID_SOURCE),
        "Run quality on this set first",
    )
    checks.pretrained("inception_v3_google-0cc3c7bd.pth")
    lpips = quality.validate_lpips()
    fix_seed(plan["seed"])
    api = runpy.run_path(str(quality.KID_SOURCE))
    model = api["InceptionV3FeatureExtractor"]().to(args.device).eval()
    vgg = lpips.LPIPS(net="vgg", version="0.1", verbose=False).to(args.device).eval()
    result = {}
    flat = []
    with TemporaryDirectory(dir=args.run, prefix=".normal-control-") as tmp:
        for p, labels in plan["roster"].items():
            for d, part in labels.items():
                name = p + "/" + d
                group = [x for x in plan["tasks"] if (x["product"], x["defect"]) == (p, d)]
                real = [args.mvtec / p / "test" / d / f for f in part["support"] + part["test"]]
                n = len(part["support"])
                generated = [artifacts(args.run, x)[0] for x in group]
                normal = normal_inputs(args.run, group, Path(tmp))
                # Reuse the actual real and synthetic subset indices, including the holdout draw.
                rng = np.random.get_state()
                dist = quality.pairwise_lpips(vgg, real[:n] + normal, args.device)
                scores = dict(
                    **quality.kid_scores(api, model, real, n, normal), **quality.cluster_scores(dist, n)
                )
                np.random.set_state(rng)
                repeated = quality.kid_scores(api, model, real, n, generated)
                full = original["labels"][name]
                for key, value in repeated.items():
                    if full[key] is not None:
                        require(abs(full[key] - value) < 1e-4, f"Unmatched KID subsamples for {name}")
                # Advance the original RNG for any extra within-cluster sampling on larger runs.
                for count in full["clusters"]:
                    if count > 50:
                        np.random.choice(count, 50, replace=False)
                result[name] = scores
                for variant, record in (("normal", scores), ("generated", full)):
                    flat.append(
                        dict(
                            product=p,
                            defect=d,
                            variant=variant,
                            **{
                                k: record[k]
                                for k in ("kid_all", "kid_holdout", "ic_lpips", "within_pairs")
                            },
                        )
                    )
                print(name, scores, flush=True)
    table(args.run / "report" / "background.csv", flat)
    dump(
        args.run / "background.json",
        dict(
            runner=sha(__file__),
            quality=sha(args.run / "quality.json"),
            generated=info["set_sha"],
            labels=result,
        ),
    )
