"""Files behind the CTGS view on /projects/ (static/ctgs/):

    python tools/export_ctgs.py SCENE.ply VOLUME.npy

SCENE is a trained CTGS scene, VOLUME the CT volume it was trained on (uint16, z y x).
bunny.bin.gz: uint32 header length, JSON header, then one plane per number, bulk Gaussians first: x, y, z (low bytes, high bytes),
log sigma x 3, opacity, attenuation, quaternion x 4.  static/js/ctgs.js reads it.  slices.webp: every STEPth slice, COLUMNS per row."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

STEP, COLUMNS, VOXEL = 4, 9, 0.2006     # slices kept, tiles per row, voxel size in mm

raw = Path(sys.argv[1]).read_bytes()
start = raw.index(b"end_header\n") + 11
lines = [x.split() for x in raw[:start].decode().splitlines()]
kinds = {"float": "<f4", "uchar": "u1", "int": "<i4"}
n = int(next(x[2] for x in lines if x[:2] == ["element", "vertex"]))
ply = np.frombuffer(raw, np.dtype([(x[2], kinds[x[1]]) for x in lines if x[0] == "property"]), n, start)
volume = np.load(sys.argv[2]) / np.float32(65535)
size = np.array(volume.shape[::-1], float)

columns = lambda *names: np.stack([ply[c] for c in names], 1).astype(float)
p = columns("x", "y", "z") / VOXEL - 0.5                 # in voxels; the scene has voxel i at (i + 0.5) VOXEL, the page at i
s = np.maximum(columns("scale_0", "scale_1", "scale_2") - np.log(VOXEL), -3)   # thinner than 0.05 voxel shows no difference
q = columns("rot_0", "rot_1", "rot_2", "rot_3")
q /= np.linalg.norm(q, axis=1, keepdims=True)
opacity = 1 / (1 + np.exp(-ply["opacity"].astype(float)))
value = np.logaddexp(0, ply["atten_logit"].astype(float))
bulk = ply["region_type"] == 1
low, high = np.floor(s.min() * 10) / 10, np.ceil(s.max() * 10) / 10
top = float(np.ceil(value.max() * 100) / 100)

grid = np.rint(p / size.max() * 65535)
assert grid.min() >= 0 and grid.max() <= 65535
grid = grid.astype(np.int64)
morton = sum((grid[:, c] >> 6 + b & 1) << 3 * b + c for b in range(10) for c in range(3))
order = np.lexsort((morton, ~bulk))
byte = lambda a: np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)
planes = [grid & 255, grid >> 8, byte((s - low) / (high - low)), byte(opacity)[:, None], byte(value / top)[:, None],
          np.rint(q * 127).astype(np.int8).view(np.uint8)]
body = b"".join(a[order, c].astype(np.uint8).tobytes() for a in planes for c in range(a.shape[1]))
air = float(np.median(volume[volume < volume.max() / 2]))
meta = json.dumps(dict(count=n, bulk=int(bulk.sum()), size=size.astype(int).tolist(), step=STEP, columns=COLUMNS, sigma=[low, high], top=top, air=round(air, 4))).encode()
out = Path(__file__).resolve().parents[1] / "static/ctgs"
out.mkdir(exist_ok=True)
(out / "bunny.bin.gz").write_bytes(gzip.compress(np.array([len(meta)], "<u4").tobytes() + meta + body, 9, mtime=0))

slices = volume[::STEP]
rows = -(-len(slices) // COLUMNS)
sheet = np.zeros((rows * volume.shape[1], COLUMNS * volume.shape[2]), np.uint8)
for i, a in enumerate(slices):
    y, x = i // COLUMNS * a.shape[0], i % COLUMNS * a.shape[1]
    sheet[y:y + a.shape[0], x:x + a.shape[1]] = np.rint(a * 255)
Image.fromarray(sheet).save(out / "slices.webp", quality=93, method=6)
print(meta.decode(), *((f.name, f.stat().st_size) for f in sorted(out.iterdir())))
