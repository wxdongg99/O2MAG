"""Replay the author's pinned, Python-only notebook cells in order. No modified sampler."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

NOTEBOOK_SHA = "3c1e746aa794612630157951d5c638cc9b88813ce555c4a4b2d2da915eca5c30"


def cells(path, model):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != NOTEBOOK_SHA:
        raise ValueError("Expected upstream ff4d678 edit_anomaly_mask.ipynb")
    old = "model_path = '/data1/Shared/Models/stable-diffusion-v1-5'"
    for index, cell in enumerate(json.loads(raw)["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            yield index, code.replace(old, f"model_path = {str(model)!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "model", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    source, model, out = [p.resolve() for p in (args.source, args.model, args.out)]
    if out.exists():
        raise FileExistsError(f"Existing result: {out}. Choose a new --run.")
    sys.path.insert(0, str(source))
    os.chdir(source)
    notebook = source / "edit_anomaly_mask.ipynb"
    state = {"__name__": "__main__"}
    executed = []
    for i, code in cells(notebook, model):
        print("cell", i, flush=True)
        exec(compile(code, f"{notebook.name}:cell-{i}", "exec"), state)
        executed.append(i)
    editor = state["editor"]
    torch = state["torch"]
    if editor.cur_step != 50 or editor.num_att_layers != 32 or state["opt_embeddings"] is None:
        raise ValueError("Incomplete generation or missing released vector")
    out.mkdir(parents=True, exist_ok=False)
    state["pil_image"].save(out / "image.png")
    state["transforms"].ToPILImage()(state["source_mask"].cpu()).save(out / "target.png")
    details = dict(
        source=NOTEBOOK_SHA,
        cells=executed,
        steps=editor.cur_step,
        layers=editor.num_att_layers,
        embedding=list(state["opt_embeddings"].shape),
        selected=torch.where(state["equalizer"][0] > 1)[0].tolist(),
        source_mask_pixels=int(state["source_mask"].sum()),
        guidance=7.5,
        gpu=torch.cuda.get_device_name(),
        peak_mib=torch.cuda.max_memory_allocated() // 2**20,
    )
    (out / "receipt.json").write_text(json.dumps(details, indent=2) + "\n")
    print(details, flush=True)


if __name__ == "__main__":
    main()
