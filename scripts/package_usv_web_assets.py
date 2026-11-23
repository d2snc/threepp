#!/usr/bin/env python3
"""Validate and stage only the assets consumed by usv_radar_sonar_web."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys


def digest(path: pathlib.Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def destination(relative: pathlib.PurePosixPath) -> pathlib.PurePosixPath:
    if relative.parts[:2] == ("geodata", "aalesund"):
        return pathlib.PurePosixPath("aalesund", *relative.parts[2:])
    return pathlib.PurePosixPath("usv", relative.name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=pathlib.Path(__file__).resolve().parents[1], type=pathlib.Path)
    parser.add_argument("--manifest", default="examples/webgpu/usv_assets.json")
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    manifest_path = repo / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    failures: list[str] = []
    actual: dict[str, str] = {}
    for name, expected in manifest["files"].items():
        path = repo / name
        if not path.is_file():
            failures.append(f"missing: {name}")
            continue
        value = digest(path)
        actual[name] = value
        if value != expected:
            failures.append(f"sha256: {name}\n  expected {expected}\n  actual   {value}")
    if failures:
        print("USV WebGPU assets are incomplete or do not match the recorded inputs:", file=sys.stderr)
        print("\n".join(f"  {line}" for line in failures), file=sys.stderr)
        print("\nGenerate boat files from python/examples/usv with:", file=sys.stderr)
        print("  blender -b --python build_mariner_blender.py", file=sys.stderr)
        print("  blender -b --python build_otter_blender.py", file=sys.stderr)
        print("  blender -b --python build_otterx_blender.py", file=sys.stderr)
        print("Fetch Ålesund with:", file=sys.stderr)
        print("  python scripts/geodata/fetch_norway_terrain.py --region aalesund", file=sys.stderr)
        return 2

    stamp = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    stamp_path = args.out / ".asset-stamp"
    if stamp_path.is_file() and stamp_path.read_text().strip() == stamp:
        print(f"USV WebGPU assets unchanged: {args.out}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    for name in actual:
        relative = pathlib.PurePosixPath(name)
        target = args.out / destination(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, target)
    (args.out / "sha256.json").write_text(
        json.dumps({str(destination(pathlib.PurePosixPath(k))): v for k, v in actual.items()},
                   indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stamp_path.write_text(stamp + "\n", encoding="ascii")
    total = sum((repo / name).stat().st_size for name in actual)
    print(f"Staged {len(actual)} files ({total / 1024 / 1024:.1f} MiB) in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
