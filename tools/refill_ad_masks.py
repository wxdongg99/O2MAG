"""Generate the additional Grid mask candidates with the external AnomalyDiffusion environment."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch

SOURCE = "b85297f333ebfc59b3863338445b81363efb9761"
BATCH = 8
REQUESTS = (("metal_contamination", 140, 11401), ("glue", 18, 11501), ("broken", 18, 11601))


def seed(value):
    random.seed(value)
    torch.manual_seed(value)
    np.random.seed(value)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Parent of source/ and extra/")
    parser.add_argument("--mvtec", type=Path, required=True)
    parser.add_argument("--memory-mib", type=int, default=6800)
    args = parser.parse_args()
    root = args.work.resolve()
    mvtec = args.mvtec.resolve()
    if (root / "commit").read_text().strip() != SOURCE:
        raise ValueError("Supply the documented AnomalyDiffusion snapshot")
    os.chdir(root / "source")
    sys.path.insert(0, str(Path.cwd()))
    import generate_mask as native

    if Path(native.__file__).resolve() != Path.cwd() / "generate_mask.py":
        raise ImportError("Incorrect mask generator")
    torch.set_num_threads(3)
    device = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info()
    if free < (args.memory_mib + 1000) * 2**20:
        raise ValueError("Insufficient CUDA memory")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 2**20 / total)
    seed(8381)
    cfg = native.OmegaConf.load("configs/latent-diffusion/txt2img-1p4B-finetune.yaml")
    net = native.load_model_from_config(cfg, "./models/ldm/text2img-large/model.ckpt")
    net.eval().requires_grad_(False)
    for label, needed, start in REQUESTS:
        path = root / "extra" / "grid" / label
        receipt = path / "results.json"
        cp = Path("logs/mask-checkpoints") / ("grid-" + label) / "checkpoints/embeddings.pt"
        if receipt.is_file():
            previous = json.loads(receipt.read_text())
            if (
                previous["seed"] != start
                or previous["sha"] != digest(cp)
                or previous["source"] != SOURCE
                or any(digest(path / row["name"]) != row["sha"] for row in previous["rows"])
            ):
                raise ValueError(f"Changed mask inputs or files in {path}")
            continue
        if path.exists() and any(path.iterdir()):
            raise ValueError(f"Preserve the partial run and choose a fresh directory for {path}")
        path.mkdir(parents=True, exist_ok=True)
        net.embedding_manager.load(str(cp))
        net.to(device)
        data = native.Personalized_mvtec_mask(str(mvtec), "grid", label, repeats=10000)
        loader = native.DataLoader(data, batch_size=BATCH, shuffle=False, drop_last=True)
        records = []
        seen = set()
        seed(start)
        with torch.no_grad(), net.ema_scope():
            for i, batch in enumerate(loader):
                images = net.log_images(
                    batch, sample=True, inpaint=False, unconditional_only=True, ddim_steps=100
                )
                for j, mask in enumerate(images["samples_scaled"]):
                    pixels = (mask.mean(0).unsqueeze(0) > 0.8).float()
                    if not native.check_mask(pixels) or not pixels.any():
                        continue
                    file = path / f"{i * BATCH + j:05}.jpg"
                    native.save_image(pixels, str(file))
                    with Image.open(file) as im:
                        pix = np.asarray(im.convert("L")) > 127
                    if pix.shape != (256, 256):
                        raise ValueError(pix.shape)
                    hashed = sha256(np.packbits(pix)).hexdigest()
                    if pix[::4, ::4].any() and not pix[::4, ::4].all():
                        seen.add(hashed)
                    records.append(dict(name=file.name, sha=digest(file), pixels=hashed))
                print(time.strftime("%T"), label, i, len(seen), needed, flush=True)
                if len(seen) >= needed:
                    break
                if i >= 350:
                    raise ValueError("Low yield")
        if len(seen) < needed:
            raise ValueError("Not enough valid candidates")
        doc = dict(sha=digest(cp), source=SOURCE, seed=start, batch=BATCH, rows=records)
        receipt.write_text(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
