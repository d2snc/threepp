import sys
from pathlib import Path

import numpy as np


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))

from demo_common import read_radiance_hdr, write_radiance_hdr  # noqa: E402


def test_write_radiance_hdr_uses_scanline_packets_for_wide_images(tmp_path):
    height, width = 6, 16
    rgb = np.empty((height, width, 3), dtype=np.float32)
    for y in range(height):
        rgb[y] = (0.15 + 0.1 * y, 0.25 + 0.05 * y, 0.4 + 0.02 * y)

    path = tmp_path / "wide.hdr"
    write_radiance_hdr(path, rgb)

    data = path.read_bytes()
    resolution = data.index(b"-Y ")
    pixels = data.index(b"\n", resolution) + 1
    assert data[pixels:pixels + 4] == bytes((2, 2, 0, width))

    decoded = read_radiance_hdr(path)
    assert decoded.shape == rgb.shape
    assert np.all(decoded.max(axis=(1, 2)) > 0)
    np.testing.assert_allclose(decoded, rgb, rtol=0.02, atol=0.005)
