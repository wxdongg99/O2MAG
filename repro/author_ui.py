"""Use a separate UI environment. Preserve the author's Gradio widgets and generation callback."""

import argparse
import os
from pathlib import Path
import sys
import urllib.request

from repro.author import snapshot
from repro.common import dump, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--smoke", action="store_true", help="open loopback, exercise example 1, then close"
    )
    args = parser.parse_args()
    setup()
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    source = snapshot(args.run.absolute())
    out = args.run.absolute() / "ui"
    if args.smoke and out.exists():
        raise FileExistsError(f"Existing UI smoke test: {out}. Omit --smoke to open the app.")
    model = args.model.resolve()
    os.chdir(source)
    sys.path.insert(0, str(source))
    path = source / "app_edit_anomaly_mask.py"
    code = path.read_text().replace(
        'MODEL_PATH = "/data1/Shared/Models/stable-diffusion-v1-5"', f"MODEL_PATH = {str(model)!r}"
    )
    scope = {"__name__": "upstream_ui", "__file__": str(path)}
    exec(compile(code, str(path), "exec"), scope)
    app = scope["demo"].queue(api_open=False)
    if not args.smoke:
        app.launch(share=False, server_name="127.0.0.1")
        return
    from gradio_client import Client, handle_file

    try:
        _, url, _ = app.launch(share=False, server_name="127.0.0.1", prevent_thread_lock=True)
        with urllib.request.urlopen(url, timeout=10) as res:
            if res.status != 200:
                raise RuntimeError("Gradio not available")
        preset = scope["EXAMPLES"][0]
        files = [
            handle_file(str(source / preset[key]))
            for key in ("normal", "reference", "normal_mask", "reference_mask")
        ]
        client = Client(url, verbose=False)
        img, status = client.predict(
            *files,
            preset["prompt"],
            preset["focus_word"],
            0.0,
            0.1,
            0.4,
            0.8,
            9,
            16,
            preset["ref_prompt"],
            preset["src_prompt"],
            api_name="/generate_anomaly",
        )
        if not img:
            raise RuntimeError(status)
        from PIL import Image

        out.mkdir(exist_ok=False)
        with Image.open(img) as image:
            image.convert("RGB").save(out / "image.png")
        dump(
            out / "receipt.json",
            dict(
                checked_ui=True,
                prompt=preset["prompt"],
                status=status,
                device=str(scope["DEVICE"]),
                ago=False,
            ),
        )
    finally:
        app.close()


if __name__ == "__main__":
    main()
