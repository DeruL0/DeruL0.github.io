"""Files behind the octree view on /projects/ (static/octree/): the stored reconstructions and matching slices of the scan.

    python tools/export_octree.py VOL_GT.npy 2mb=RUN_DIR 8mb=RUN_DIR

RUN_DIR holds model.npz (schema typed_octree_bfs_v6, 48^3 roots, value tolerance 0.001).  The .bin keeps its fields as
they are, without the zip and the JSON header; static/js/octree-worker.js reads it.  Update _data/octree.yml to match."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Y0, X0, DY, DX = 98, 20, 693, 970      # the box shown on the page, in voxels (`view` in _data/octree.yml)
SLICES = range(100, 641, 10)
AIR, DENSE = 0.12, 0.75                 # attenuation at the two ends of RAMP (all three as in the worker)
RAMP = np.array([[0, 233, 237, 242], [0.25, 190, 206, 226], [0.5, 112, 143, 188], [1, 30, 50, 82]])
FIELDS = (("step_geometry", "<u4"), ("block_base", "<u2"), ("block_width", "u1"), ("root_bits", "u1"), ("masks", "u1"),
          ("types", "u1"), ("values", "u1"))

out = Path(__file__).resolve().parents[1] / "static/octree"
(out / "ct").mkdir(parents=True, exist_ok=True)
for arg in sys.argv[2:]:
    name, run = arg.split("=", 1)
    f = np.load(Path(run) / "model.npz")
    h = json.loads(str(f["header"][0]))
    assert h["schema"] == "typed_octree_bfs_v6" and h["levels"][0] == [48, 48, 48] and h["value_tolerance"] == 0.001, h
    data = np.array([h["leaves"], len(f["step_geometry"]), len(f["masks"])], "<u4").tobytes()
    (out / f"{name}.bin").write_bytes(data + b"".join(f[k].astype(t).tobytes() for k, t in FIELDS))

volume = np.load(sys.argv[1], mmap_mode="r")
for z in SLICES:
    a = np.array(volume[z, Y0:Y0 + DY, X0:X0 + DX])
    g = np.clip((a - AIR) / (DENSE - AIR), 0, 1)
    rgb = np.stack([np.interp(g, RAMP[:, 0], RAMP[:, k]) for k in (1, 2, 3)], -1)
    Image.fromarray((rgb + 0.5).astype(np.uint8)).save(out / f"ct/{z}.webp", quality=92, method=6)
