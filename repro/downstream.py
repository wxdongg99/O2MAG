"""Small, seeded runs with the release's datasets, networks, losses and training budgets."""

import gc
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset
from torchvision.models import resnet34, ResNet34_Weights

from eval.unet_utils import data_loader as source
from eval.unet_utils.loss import FocalLoss
from eval.unet_utils.model_unet import DiscriminativeSubNetwork
from repro import checks, metrics
from repro.common import ROOT, atomic, dump, fix_seed, lease, read, require, sha

EPOCHS = {"classification": 30, "localization": 200}
BATCH = 8
LR = 1e-4


class Aligned:
    """The upstream crop/paste expects the 512px image and 256px mask on one grid."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image, mask):
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
        return self.transform(image, mask)


def train_files(run, plan, product):
    from repro.generate import artifacts

    groups = {d: [] for d in sorted(plan["roster"][product])}
    for row in sorted(plan["tasks"], key=lambda r: r["index"]):
        if row["product"] == product:
            groups[row["defect"]].append(artifacts(run, row)[:2])
    return groups


def classification_data(paths, product, groups):
    train = source.MVTec_classification_train(paths, product)
    labels = sorted(groups)
    train.anomaly_names = labels
    # The released classifier assumes <i>.jpg. Read the generated PNGs without recompression.
    train.img_paths = [str(image) for label in labels for image, _ in groups[label]]
    train.labels = [i for i, label in enumerate(labels) for _ in groups[label]]
    require(
        train.length == len(train.labels) and len(train) == 5 * train.length,
        "Bad classification loader count",
    )
    test = source.MVTec_classification_test(paths, product, labels)
    test.samples = test.img_paths
    # The released classification transform is deterministic. Cache it once, repeat its indices.
    xy = [train[i] for i in range(train.length)]
    dataset = TensorDataset(torch.stack([x for x, _ in xy]), torch.tensor([y for _, y in xy]))
    return ConcatDataset([dataset] * 5), test


def localization_data(paths, product, groups, roster):
    train = source.MVTec_Anomaly_Detection(paths, product, length=500)
    labels = sorted(groups)
    require(sorted(train.anomaly_names) == sorted(train.extra_anomaly_names) == labels, "Unknown label")
    # Do not depend on the order of os.listdir across filesystems.
    for pre, field in (("", "anomaly_names"), ("extra_", "extra_anomaly_names")):
        order = [getattr(train, field).index(d) for d in labels]
        for suffix in ("img_paths", "mask_paths"):
            setattr(train, pre + suffix, [getattr(train, pre + suffix)[i] for i in order])
        setattr(train, field, labels)
    for i, d in enumerate(labels):
        found = list(zip(map(Path, train.img_paths[i]), map(Path, train.mask_paths[i])))
        require(found == groups[d], f"Image/mask order mismatch for {d}")
        reference = [Path(paths.mvtec_path) / product / "test" / d / f for f in roster[d]["support"]]
        require(list(map(Path, train.extra_img_paths[i])) == reference, f"Reference pool mismatch: {d}")
    train.good_files.sort()
    train.augmentation = Aligned(train.augmentation)
    test = source.MVTecDRAEMTestDataset_partial(
        str(Path(paths.mvtec_path) / product / "test"), [256, 256]
    )
    test.images.sort()
    test.samples = test.images
    return train, test


def datasets(args, product, task, plan):
    paths = SimpleNamespace(generated_data_path=str(args.run / "generated"), mvtec_path=str(args.mvtec))
    groups = train_files(args.run, plan, product)
    roster = plan["roster"][product]
    expected = {f"{product}/test/{d}/{f}" for d, row in roster.items() for f in row["test"]}
    if task == "classification":
        train, test = classification_data(paths, product, groups)
    else:
        train, test = localization_data(paths, product, groups, roster)
        expected.update(f for f in plan["real"] if f.startswith(f"{product}/test/good/"))
    ids = [Path(f).relative_to(args.mvtec).as_posix() for f in test.samples]
    require(len(ids) == len(expected) and set(ids) == expected, "Test set mismatch")
    return train, test, ids


class Holdout:
    def __init__(self, test, task, device):
        self.task = task
        self.device = device
        if task == "classification":
            images, labels = next(iter(DataLoader(test, batch_size=len(test))))
            self.labels = labels.numpy()
            self.images = images
            self.batch = 100
        else:
            fixed = next(iter(DataLoader(test, batch_size=len(test))))
            self.images = fixed["image"][:, [2, 1, 0]]
            self.labels = fixed["has_anomaly"][:, 0].numpy()
            self.scorer = metrics.Localization(self.labels, fixed["mask"][:, 0].numpy())
            self.batch = BATCH

    @torch.no_grad()
    def predict(self, model):
        model.eval()
        outputs = torch.cat([model(x.to(self.device)) for x in self.images.split(self.batch)])
        if self.task == "classification":
            logits = outputs.cpu().numpy()
            return metrics.classify(self.labels, logits), dict(labels=self.labels, logits=logits)
        maps = torch.softmax(outputs, dim=1)[:, 1:2]
        scores = (
            torch.nn.functional.avg_pool2d(maps, 21, stride=1, padding=10).amax((1, 2, 3)).cpu().numpy()
        )
        pred = maps[:, 0].cpu().numpy()
        return self.scorer.score(scores, pred), dict(labels=self.labels, scores=scores, maps=pred)


def initialize(module):
    if isinstance(module, torch.nn.Conv2d):
        torch.nn.init.normal_(module.weight, 0.0, 0.02)
    elif isinstance(module, torch.nn.BatchNorm2d):
        torch.nn.init.normal_(module.weight, 1.0, 0.02)
        torch.nn.init.zeros_(module.bias)


def network(task, n, device):
    if task == "classification":
        checks.pretrained("resnet34-b627a593.pth")
        model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1, progress=False)
        model.fc = torch.nn.Linear(model.fc.in_features, n)
        return model.to(device), torch.nn.CrossEntropyLoss()
    model = DiscriminativeSubNetwork(in_channels=3, out_channels=2).to(device)
    model.apply(initialize)
    return model, FocalLoss()


def train_epoch(model, loader, criterion, optimizer, task, device):
    model.train()
    total = torch.zeros((), device=device)
    for batch in loader:
        x, y = batch if task == "classification" else (batch["image"], batch["mask"])
        optimizer.zero_grad(set_to_none=True)
        output = model(x.to(device, non_blocking=True))
        if task == "localization":
            output = torch.softmax(output, dim=1)
        loss = criterion(output, y.to(device, non_blocking=True))
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(x)
    require(torch.isfinite(total).item(), "Non-finite epoch loss")
    return total.item() / len(loader.dataset)


def save_predictions(dest, arrays):
    with atomic(dest) as tmp:
        np.savez(tmp, **arrays)


def run_spec(args, product, task, seed, info):
    files = [Path(__file__), Path(metrics.__file__), *(ROOT / "eval" / "unet_utils").glob("*.py")]
    return dict(
        product=product,
        task=task,
        seed=seed,
        plan=sha(args.run / "plan.json"),
        generated=info["set_sha"],
        epochs=EPOCHS[task],
        lr=LR,
        batch=BATCH,
        workers=args.workers if task == "localization" else 0,
        code={p.name: sha(p) for p in sorted(files)},
    )


def validated(folder, spec):
    receipt = read(folder / "done.json")
    require(
        receipt["spec"] == spec and len(receipt["history"]) == spec["epochs"],
        f"Stale evaluation {folder}",
    )
    for name in ("final.pt", "final.npz", "peak.npz"):
        require(
            sha(folder / name) == receipt["files"][name], f"Changed score artifact: {folder / name}"
        )
    return receipt


def fit(args, plan, folder, spec, dataset, holdout, test_ids):
    start = time.monotonic()
    product, task, epochs = spec["product"], spec["task"], spec["epochs"]
    labels = sorted(plan["roster"][product])
    fix_seed(spec["seed"])
    model, criterion = network(task, len(labels), args.device)
    opt = torch.optim.Adam(model.parameters(), lr=spec["lr"])
    schedule = torch.optim.lr_scheduler.MultiStepLR(opt, [epochs * 0.8, epochs * 0.9], gamma=0.2)
    workers = spec["workers"]
    loader = DataLoader(
        dataset,
        batch_size=spec["batch"],
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=args.device.startswith("cuda"),
    )
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, loader, criterion, opt, task, args.device)
        schedule.step()
        scores, arrays = holdout.predict(model)
        row = dict(epoch=epoch, loss=loss, seconds=time.monotonic() - start, scores=scores)
        history.append(row)
        if not best or metrics.selection(scores) > metrics.selection(best["scores"]):
            best = row
            save_predictions(folder / "peak.npz", arrays)
        if epoch in (1, epochs) or epoch % 10 == 0:
            print(
                time.strftime("%T"),
                product,
                task,
                spec["seed"],
                epoch,
                round(row["seconds"], 2),
                scores,
                flush=True,
            )
            dump(folder / "progress.json", dict(spec=spec, history=history))
    if task == "localization":
        holdout.scorer.crosscheck(arrays["maps"], scores)
    save_predictions(folder / "final.npz", arrays)
    with atomic(folder / "final.pt") as tmp:
        torch.save(dict(model=model.state_dict(), labels=labels, epoch=epochs, task=task), tmp)
    stamps = {f: sha(folder / f) for f in ("final.pt", "final.npz", "peak.npz")}
    dump(
        folder / "done.json",
        dict(
            spec=spec,
            files=stamps,
            labels=labels,
            test_ids=test_ids,
            history=history,
            test_selected=best,
            final=history[-1],
            torch=str(torch.__version__),
            device=args.device,
            gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
        ),
    )
    (folder / "progress.json").unlink(missing_ok=True)


def evaluate(args):
    from repro.common import checked_plan

    cv2.setNumThreads(1)
    tasks = list(EPOCHS) if args.task == "both" else [args.task]
    for p in checks.products(checked_plan(args.run), args.product):
        plan, info = checks.verify(args, p)
        for task in tasks:
            data = None
            for seed in args.seeds:
                spec = run_spec(args, p, task, seed, info)
                folder = args.run / "evaluation" / p / task / str(seed)
                with lease(folder / "lock") as own:
                    if not own:
                        continue
                    if (folder / "done.json").exists():
                        validated(folder, spec)
                        print("verified", folder, flush=True)
                        continue
                    if data is None:
                        data, test, ids = datasets(args, p, task, plan)
                        holdout = Holdout(test, task, args.device)
                    fit(args, plan, folder, spec, data, holdout, ids)
                    validated(folder, spec)
                    gc.collect()
            del data
