#!/usr/bin/env python3
"""Apply the native USV's ground-truth checks to a WebGPU ?shot=12&audit=1 capture."""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/examples/usv"))
import rs_truth  # noqa: E402


def read_capture(path):
    data = path.read_bytes()
    if data[:8] != b"3PPUSV1\0":
        raise ValueError("not a threepp WebGPU USV audit capture")
    header_size, = struct.unpack_from("<I", data, 8)
    start = 12 + header_size
    header = json.loads(data[12:start])
    arrays = {}
    for name, entry in header["arrays"].items():
        shape = tuple(entry["shape"])
        arrays[name] = np.frombuffer(data, dtype=entry["dtype"], count=int(np.prod(shape)),
                                     offset=start + entry["offset"]).reshape(shape)
    return header, arrays


def score(header, arrays):
    def grid(name):
        survey = rs_truth.HeightGrid.__new__(rs_truth.HeightGrid)
        vars(survey).update(header["grids"][name], h=arrays[name])
        return survey

    poses = arrays["poses"]
    radar = SimpleNamespace(**header["radar"], snr_db=arrays["radar_snr"], label=arrays["radar_label"],
                            time=arrays["radar_time"], world_bearing_deg=arrays["radar_bearing"])

    def target_pose(target):
        index = target["traffic"]
        if index < 0:
            x, _, z = target["position"]
            return lambda _: (x, z)
        return lambda t: (float(np.interp(t, poses[:, 0], poses[:, index])),
                          float(np.interp(t, poses[:, 0], poses[:, index + 1])))

    rt = {r["id"]: (r["name"], target_pose(r), r["radius"], r["top"]) for r in header["radar_targets"]}
    st = {r["id"]: (r["name"], r["position"], r["radius"]) for r in header["sonar_targets"]}
    not_land = {60001, 60002, 61000, 61002, *rt, *st}
    radar_result = rs_truth.radar_truth(radar, radar, poses[:, :4], grid("radar_height"), rt,
                                       not_land, radar.threshold_db)

    sonar = SimpleNamespace(**header["sonar"], bearings_deg=arrays["sonar_bearing"], level_db=arrays["sonar_level"],
                            label=arrays["sonar_label"], label_kind=arrays["sonar_kind"])
    matrix = np.asarray(sonar.world_column_major, dtype=float).reshape((4, 4), order="F")
    sonar_result = rs_truth.sonar_truth(sonar, sonar, matrix, grid("sonar_height"), st, not_seabed=(60001, 60002))
    return rs_truth.strip_arrays({"radar": radar_result, "sonar": sonar_result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    result = json.dumps(score(*read_capture(args.capture)), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
