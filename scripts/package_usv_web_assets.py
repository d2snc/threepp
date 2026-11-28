#!/usr/bin/env python3
"""Validate and stage only the assets consumed by usv_radar_sonar_web."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile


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
    parser.add_argument("--packager", type=pathlib.Path, help="the active emsdk's tools/file_packager.py")
    parser.add_argument("--package-dir", type=pathlib.Path, help="directory for the data bundle and its loader")
    args = parser.parse_args()
    if bool(args.packager) != bool(args.package_dir):
        parser.error("--packager and --package-dir must be given together")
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
        print("  python scripts/geodata/fetch_norway_terrain.py --preset aalesund "
              "--include-paths --buildings --landuse --texture topo", file=sys.stderr)
        return 2

    stamp = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    stamp_path = args.out / ".asset-stamp"
    package = args.package_dir.resolve() / "usv_radar_sonar_web.data" if args.package_dir else None
    if package:
        loader = package.with_suffix(".assets.js")
        compressed = package.with_suffix(".data.gz")
        stamp = hashlib.sha256((stamp + digest(args.packager) + digest(pathlib.Path(__file__))).encode()).hexdigest()
    if (stamp_path.is_file() and stamp_path.read_text().strip() == stamp
            and (not package or all(p.is_file() for p in (package, loader, compressed)))):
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
    if package:
        package.parent.mkdir(parents=True, exist_ok=True)
        staged = args.out.resolve()
        mounts = [destination(pathlib.PurePosixPath(name)).as_posix() for name in actual]
        mounts.append("sha256.json")
        with tempfile.TemporaryDirectory(prefix="usv-pack-", dir=package.parent) as tmp:
            tmp_dir = pathlib.Path(tmp)
            subprocess.run(
                [sys.executable, str(args.packager.resolve()), package.name, "--preload",
                 *(f"{staged / mount}@/assets/{mount}" for mount in mounts),
                 f"--js-output={loader.name}", "--no-node", "--quiet"],
                cwd=tmp_dir, check=True,
            )
            with (tmp_dir / package.name).open("rb") as source, (tmp_dir / compressed.name).open("wb") as gzip_file:
                with gzip.GzipFile(filename="", fileobj=gzip_file, mode="wb", compresslevel=6, mtime=0) as output:
                    shutil.copyfileobj(source, output)
            for path in (package, loader, compressed):
                (tmp_dir / path.name).replace(path)
        print(f"Packaged {package.name}: {compressed.stat().st_size / 1024 / 1024:.1f} MiB gzip")
    stamp_path.write_text(stamp + "\n", encoding="ascii")
    total = sum((repo / name).stat().st_size for name in actual)
    print(f"Staged {len(actual)} files ({total / 1024 / 1024:.1f} MiB) in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
