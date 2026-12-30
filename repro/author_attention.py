"""Enable the visualization blocks in ff4d678 without changing the normal batch path."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

VIS_SHA = "391dbca96f5fdf21c27b49ac2eea0f273ffd78eabaa444370bc91d1041f9cae3"
P2P_SHA = "0128d05e4fb89cafd370fe93615aa6ec018a804b09dde71e653d72850d60eb73"


def checked(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(path)
    return content.decode()


def prepare_script(source, model, normal, mask):
    raw = checked(source / "visualization_attention_map.py", VIS_SHA).splitlines()
    lines = []
    for i, line in enumerate(raw, 1):
        # The release leaves the editor, target output and plots commented.
        if 231 <= i <= 238 or 242 <= i <= 260:
            line = line.removeprefix("# ")
        if i <= 260:
            lines.append(line)
    code = "\n".join(lines)
    for old, new in [
        ("'/data1/Shared/Models/stable-diffusion-v1-5'", repr(str(model))),
        ('"./data_agument/hazelnut/400.png"', repr(str(normal))),
        ('"./generated_mask/hazelnut/crack/1.jpg"', repr(str(mask))),
        ('torch.device("cuda:1")', 'torch.device("cuda:0")'),
        # The two single-prompt diagnostic images take one copy, the editor takes all three.
        ("latents=ref_start_code)", "latents=ref_start_code[:1])"),
        ("latents=source_start_code)", "latents=source_start_code[:1])"),
    ]:
        if code.count(old) != 1:
            raise ValueError(old)
        code = code.replace(old, new)
    return code


def capture(state, out):
    import torch
    from PIL import Image

    editor = state["editor"]
    vis = state["vis_utils"]
    state["pil_image"].save(out / "image.png")
    timeline = state["cross_show_time"]
    maps = editor.get_average_attention_list()
    if len(maps) != len(timeline) or editor.cur_step != 50:
        raise ValueError("Incomplete attention recording")
    # The upstream helper already loops over the entire series.
    vis.show_cross_attention_for_list(
        prompt=state["prompts"][2],
        attention_store=editor,
        tokenizer=state["tokenizer"],
        res=32,
        select=2,
        indices_to_alter=[5, 8],
        cross_show_time=timeline,
    )
    token = int(torch.where(state["equalizer"][0] > 1)[0].item())
    area = torch.nn.functional.interpolate(state["source_mask"][None, None].cpu(), (32, 32))[
        0, 0
    ].bool()
    if not area.any() or area.all():
        raise ValueError("No 32px foreground/background")
    profile = []
    for step, groups in zip(timeline, maps, strict=True):
        target = torch.cat(
            [
                m.reshape(3, -1, 32, 32, m.shape[-1])[2, :, :, :, token]
                for m in groups
                if m.shape[1] == 32**2
            ]
        ).mean(0)
        profile.append(
            dict(step=step, inside=float(target[area].mean()), outside=float(target[~area].mean()))
        )
    # Intermediate images in the original pipeline are saved at zero-based 5,10,...,45 plus final.
    for step, images in zip([6, 11, 16, 21, 26, 31, 36, 41, 46, 50], state["cross_image"], strict=True):
        state["transforms"].ToPILImage()(images[-1]).save(out / f"denoise_{step:02}.png")
    for name, features in (("Q", editor.q_store), ("V", editor.v_store)):
        for kind, layers in features.items():
            for index, tensor in enumerate(layers):
                vis.q_to_rgb(
                    tensor,
                    save_path=str(out / name) + "/",
                    type_attention=name,
                    place=kind,
                    layer_idx=index,
                )
    for i, attn in enumerate(editor.get_average_attention()[0]):
        for branch, rgb in enumerate(vis.self_attn_pca_rgb_pnp(attn, batch_size=3)):
            Image.fromarray(rgb).save(out / f"self_{i:02}_{branch}.png")
    info = dict(
        step_index=editor.target_step,
        steps=editor.cur_step,
        layers=editor.num_att_layers,
        q_layers={k: len(v) for k, v in editor.q_store.items()},
        token=token,
        cross_profile=profile,
        gpu=torch.cuda.get_device_name(),
        peak_mib=torch.cuda.max_memory_allocated() // 2**20,
    )
    (out / "receipt.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "normal", "mask", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.absolute()
    code = prepare_script(source, args.model.resolve(), args.normal.resolve(), args.mask.resolve())
    base = checked(source / "triag/mca_p2p.py", P2P_SHA)
    # README: substitute AttentionStore only for attention visualization.
    patched = base.replace("McaControlReplace(AttentionBase):", "McaControlReplace(AttentionStore):")
    if patched == base:
        raise ValueError("Could not enable attention storage")
    out.mkdir(parents=True, exist_ok=False)
    (out / "cross_attention").mkdir()
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        shutil.copytree(source / "triag", work / "triag", ignore=shutil.ignore_patterns("__pycache__"))
        (work / "triag/mca_p2p.py").write_text(patched)
        for folder in ("data", "embed_bank"):
            (work / folder).symlink_to(source / folder)
        (work / "attention_map").symlink_to(out)
        sys.path.insert(0, str(work))
        os.chdir(work)
        state = {"__name__": "__main__"}
        exec(compile(code, "visualization_attention_map.py", "exec"), state)
        capture(state, out)


if __name__ == "__main__":
    main()
