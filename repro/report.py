"""Recheck the stored predictions before reporting matched, fixed-endpoint seeds."""

import copy
import csv
import math
from statistics import mean, stdev

import numpy as np

from repro import checks, downstream, metrics, quality
from repro.common import atomic, dump, read, require, sha

METRICS = {
    "classification": ["accuracy", "macro_recall"],
    "localization": ["auroc_i", "ap_i", "f1_i", "auroc_p", "ap_p", "f1_p", "pro_p"],
}
NAMES = dict(
    accuracy="Top-1",
    macro_recall="宏召回",
    auroc_i="AUROC-I",
    ap_i="AP-I",
    f1_i="F1-I",
    auroc_p="AUROC-P",
    ap_p="AP-P",
    f1_p="F1-P",
    pro_p="PRO",
)


def replay(folder, run, holdout):
    require(
        run["test_selected"] == max(run["history"], key=lambda row: metrics.selection(row["scores"])),
        f"Wrong peak {folder}",
    )
    require(run["history"][-1] == run["final"], "Wrong final epoch")
    for name, key in (("final", "final"), ("peak", "test_selected")):
        stored = run[key]["scores"]
        with np.load(folder / (name + ".npz"), allow_pickle=False) as samples:
            require(np.array_equal(samples["labels"], holdout.labels), f"Changed labels {folder}")
            if "accuracy" in stored:
                require(metrics.classify(holdout.labels, samples["logits"]) == stored, folder)
            else:
                pred = samples["maps"]
                import torch

                scores = torch.nn.functional.avg_pool2d(torch.from_numpy(pred)[:, None], 21, 1, 10)
                require(
                    np.allclose(scores.amax((1, 2, 3)).numpy(), samples["scores"], atol=1e-6),
                    f"Unexpected image pooling {folder}",
                )
                new = holdout.scorer.score(samples["scores"], pred)
                require(all(math.isclose(v, stored[k], abs_tol=1e-10) for k, v in new.items()), folder)
                holdout.scorer.crosscheck(pred, new)


def collect(args, plan, p, task, info):
    train, test, ids = downstream.datasets(args, p, task, plan)
    del train
    test = downstream.Holdout(test, task, "cpu")
    traces = []
    fields = METRICS[task]
    for seed in args.seeds:
        folder = args.run / "evaluation" / p / task / str(seed)
        opts = copy.copy(args)
        opts.workers = read(folder / "done.json")["spec"]["workers"]
        receipt = downstream.validated(folder, downstream.run_spec(opts, p, task, seed, info))
        require(
            ids == receipt["test_ids"] and sorted(plan["roster"][p]) == receipt["labels"],
            "Changed holdout",
        )
        replay(folder, receipt, test)
        print("Verified final and selected predictions", p, task, seed, flush=True)
        traces.append(
            dict(
                seed=seed,
                final=receipt["final"]["scores"],
                best=receipt["test_selected"]["scores"],
                best_epoch=receipt["test_selected"]["epoch"],
                gpu=receipt["gpu"],
                trajectory=[
                    r["scores"][fields[0] if task == "classification" else "ap_p"]
                    for r in receipt["history"]
                ],
            )
        )
    return dict(
        n=len(ids),
        seeds=traces,
        final=aggregate(traces, fields, "final"),
        best=aggregate(traces, fields, "best"),
    )


def aggregate(traces, fields, key):
    result = {}
    for field in fields:
        values = [100 * row[key][field] for row in traces]
        result[field] = dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None)
    return result


def fmt(entry):
    text = f"{entry['mean']:.2f}"
    return text if entry["sd"] is None else text + f" ± {entry['sd']:.2f}"


def average(quality_rows):
    def avg(items):
        result = [v for v in items if v is not None]
        return mean(result) if result else None

    rows = list(quality_rows)
    out = {k: avg(r[k] for r in rows) for k in ("kid_all", "kid_holdout", "ic_lpips")}
    for k in ("inside", "outside"):
        out[k] = avg(avg(v[k] for v in r["per_image"]) for r in rows)
    return out


def write_reports(path, summary):
    products = summary["products"]
    lines = [
        "# O2MAG 小规模复现",
        "",
        f"共 {summary['images']} 张自生成图片，每类 {summary['count']} 张。"
        f"下游种子为 {', '.join(map(str, summary['seeds']))}。数值为百分数，± 表示种子间样本标准差。"
        "生成库只做一次，标准差不包含生成过程的波动。",
        "",
        "分类的 ResNet-34 只用合成缺陷微调。定位 U-Net 训练时按 50% 正常图、10% 真实参考缺陷、"
        "40% 合成缺陷抽样。评测不使用参考池，定位额外纳入所有正常测试图。",
        "",
    ]
    flat = []
    for stage, title in (
        ("final", "主结果 · 固定第 30 / 200 轮"),
        ("best", "附表 · 用测试集选轮，存在乐观偏差"),
    ):
        lines.extend(["## " + title, ""])
        for task, fields in METRICS.items():
            lines.extend(
                [
                    "| 产品 | 张数 | " + " | ".join(NAMES[k] for k in fields) + " |",
                    "|---|---:|" + "---:|" * len(fields),
                ]
            )
            for p, record in products.items():
                entry = record[task]
                values = [fmt(entry[stage][k]) for k in fields]
                lines.append(f"| {p} | {entry['n']} | " + " | ".join(values) + " |")
                for seed in entry["seeds"]:
                    epoch = downstream.EPOCHS[task] if stage == "final" else seed["best_epoch"]
                    for metric in fields:
                        flat.append(
                            [
                                p,
                                task,
                                stage,
                                seed["seed"],
                                epoch,
                                entry["n"],
                                metric,
                                seed[stage][metric],
                            ]
                        )
            lines.append("")
    lines.extend(
        [
            "## 图像质量与多样性",
            "",
            "KID × 1000 使用仓库 Inception 和 50 次子采样。全部真图口径包含参考图，留出只用测试缺陷。"
            "IC-LPIPS 在 RGB 图上按最近真实参考分组，仅统计至少含两张图的组。产品按缺陷等权平均。"
            "内外差是生成图和输入底图每通道绝对差的均值，单位为 0–255 像素值。",
            "",
            "| 产品 | KID 全部 | KID 留出 | IC-LPIPS | 掩膜内差 | 掩膜外差 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for p, record in products.items():
        values = [
            record["quality"][k] for k in ("kid_all", "kid_holdout", "ic_lpips", "inside", "outside")
        ]
        lines.append(f"| {p} | " + " | ".join("–" if v is None else f"{v:.4f}" for v in values) + " |")
    with atomic(path / "metrics.csv") as f:
        with f.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["product", "task", "endpoint", "seed", "epoch", "images", "metric", "fraction"]
            )
            writer.writerows(flat)
    with atomic(path / "summary.md") as f:
        f.write_text("\n".join(lines) + "\n")
    dump(path / "summary.json", summary)


def report(args):
    from repro.gallery import build
    from repro.diagnostics import write_details

    plan, info = checks.verify(args)
    scores = read(args.run / "quality.json")
    require(
        scores["plan"] == sha(args.run / "plan.json")
        and scores["generated"] == info["set_sha"]
        and scores["runner"] == sha(quality.__file__)
        and scores["kid"] == sha(quality.KID_SOURCE),
        "Stale image metrics",
    )
    summary = dict(seeds=args.seeds, count=plan["count"], plan=scores["plan"], products={}, **info)
    for p, labels in plan["roster"].items():
        _, subset = checks.verify(args, p)
        record = dict(
            labels=sorted(labels), quality=average(scores["labels"][p + "/" + d] for d in labels)
        )
        for task in METRICS:
            record[task] = collect(args, plan, p, task, subset)
        summary["products"][p] = record
    write_reports(args.run / "report", summary)
    build(args, summary)
    write_details(args, plan, scores, summary)
