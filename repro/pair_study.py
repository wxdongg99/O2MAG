"""Explicit product roster and immutable links to an earlier, sealed paired run."""

import argparse
from pathlib import Path
from repro.pair_audit import checked, once
from repro.author import COMMIT, link
from repro.data import pairs
from repro.pair_inputs import COUNT
from repro.common import ident, read, require, sha

PILOT = ("bottle", "grid")


def products(root):
    file = root / "study.json"
    if not file.is_file():
        return PILOT
    doc = checked(file)
    require(doc["source"] == COMMIT and doc["products"] == list(pairs()), "Bad MVTec-AD roster")
    require(set(doc["prior"]) == set(PILOT), "Missing pilot items")
    for product, expected in doc["prior"].items():
        files = dict(
            inputs=root / "checks" / (product + "-inputs.json"),
            generated=root / "checks" / (product + "-generated.json"),
            kit=root / "kits" / product / "kit.json",
        )
        require(expected == {k: sha(v) for k, v in files.items()}, f"Pilot changed: {product}")
    return tuple(doc["products"])


def attach(root, previous):
    root, previous = root.resolve(), previous.resolve()
    require(root != previous, "Use a fresh directory for the combined study")
    root.mkdir(parents=True, exist_ok=True)
    require(products(previous) == PILOT, "Expected the previous Bottle/Grid study")
    normals = read(root / "normal.json")
    require(
        set(normals) == {f"{p}/{i:03d}.png" for p in pairs() for i in range(COUNT)},
        "First run paired sources --all-products in a fresh directory",
    )
    old = read(previous / "normal.json")
    require(all(normals[k] == v for k, v in old.items()), "Prior normal manifest differs")
    body = dict(products=list(pairs()), prior={}, source=COMMIT)
    for p in PILOT:
        inputs = previous / "checks" / (p + "-inputs.json")
        generation = previous / "checks" / (p + "-generated.json")
        kit = previous / "kits" / p / "kit.json"
        require(
            checked(generation)["inputs"] == sha(inputs)
            and checked(kit)["generated"] == sha(generation),
            p,
        )
        require(len(list((previous / "evaluation" / p).glob("*/*/*/verified.json"))) == 12, p)
        rels = [
            f"{name}/{p}"
            for name in (
                "plans",
                "normal512",
                "bank",
                "replay",
                "generated",
                "kits",
                "evaluation",
                "quality",
            )
        ]
        rels.extend(
            [
                f"{name}/{a}/{p}"
                for name in ("binary", "masks", "dataset", "views")
                for a in ("ad", "qwen")
            ]
        )
        rels.extend([f"checks/{p}-{name}.json" for name in ("inputs", "generated")])
        for rel in rels:
            dest = root / rel
            src = previous / rel
            require(src.exists(), src)
            if not dest.is_symlink():
                require(not dest.exists(), dest)
                link(dest, src)
            require(dest.samefile(src), dest)
        body["prior"][p] = dict(inputs=sha(inputs), generated=sha(generation), kit=sha(kit))
    for rel in ("checks/candidate-sources.json", "qa/replay-bottle-grid-0000.json"):
        src = previous / rel
        dest = root / "prior" / Path(rel).name
        if not dest.is_symlink():
            link(dest, src)
        require(src.is_file() and src.samefile(dest), src)
    once(root / "study.json", dict(body, fingerprint=ident(body)))
    print("Combined roster:", len(products(root)), "products. Preserved", ", ".join(PILOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    attach(args.run, args.previous)


if __name__ == "__main__":
    main()
