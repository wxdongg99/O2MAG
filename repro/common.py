"""I/O shared by the small reproduction. Keep model paths and photos out of git."""

import fcntl
import hashlib
import json
import os
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return (
            hashlib.file_digest(stream, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else stream_sha(stream)
        )


def stream_sha(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def ident(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def atomic(dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, prefix=".writing-", suffix=dest.suffix, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def dump(dest, data):
    with atomic(dest) as temp:
        temp.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )


@contextmanager
def lease(path, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def fix_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup():
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[name] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def unit_key(p, d, i):
    return f"{p}/{d}/{i:03d}"


def checked_plan(run):
    path = Path(run) / "plan.json"
    plan = read(path)
    require(plan["protocol"] == "o2mag-fewshot-v1", "Unknown experiment")
    require(sha(path) == (path.parent / "plan.sha256").read_text().strip(), "Changed experiment plan")
    return plan
