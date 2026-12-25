"""Files behind the CTGS view on /projects/ (static/ctgs/):

    python tools/export_ctgs.py SCENE.ply VOLUME.npy

SCENE is a trained CTGS scene, VOLUME the CT volume it was trained on (uint16, z y x).
scene.bin.gz: uint32 header length, JSON header, then one plane per number, bulk Gaussians first: x, y, z in
steps of 8 / 65535 of the longest side, as zigzag differences from the Gaussian before (low bytes, high bytes),
log sigma x 3 (the second as a difference from the first), opacity, attenuation, quaternion x 4.  static/js/ctgs.js reads it.
slices-N.webp: every STEPth slice, COLUMNS per file; one large sheet would take a phone 55 MB to decode."""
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

byte = lambda a: np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)
sigma = byte((s - low) / (high - low))
# A Gaussian with two equal axes looks the same however it is spun about the third: store the rotation without that spin
even = np.abs(sigma[:, 0].astype(int) - sigma[:, 1]) <= 1
sigma[even, 1] = sigma[even, 0]
sigma[:, 1] -= sigma[:, 0]
w, x, y, z = q.T
axis = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
axis[bulk & (axis[:, 2] < 0)] *= -1                      # inside, both directions are the same too
plain = np.stack([1 + axis[:, 2], -axis[:, 1], axis[:, 0], 0 * w], 1)
plain[axis[:, 2] < -0.999999] = 0, 1, 0, 0
q[even] = (plain / np.linalg.norm(plain, axis=1, keepdims=True))[even]

grid = np.rint(p / size.max() * 65535 / 8)               # to 0.05 voxel
assert grid.min() >= 0 and grid.max() <= 8191
grid = grid.astype(np.int64)
morton = sum((grid[:, c] >> 3 + b & 1) << 3 * b + c for b in range(10) for c in range(3))
order = np.lexsort((morton, ~bulk))
step = np.diff(grid[order], axis=0, prepend=0)
turns = np.empty_like(grid)
turns[order] = step << 1 ^ step >> 63
planes = [turns & 255, turns >> 8, sigma, byte(opacity)[:, None], byte(value / top)[:, None],
          np.rint(q * 127).astype(np.int8).view(np.uint8)]
body = b"".join(a[order, c].astype(np.uint8).tobytes() for a in planes for c in range(a.shape[1]))
air = float(np.median(volume[volume < volume.max() / 2]))
meta = json.dumps(dict(count=n, bulk=int(bulk.sum()), size=size.astype(int).tolist(), step=STEP, columns=COLUMNS, sigma=[low, high], top=top, air=round(air, 4))).encode()
out = Path(__file__).resolve().parents[1] / "static/ctgs"
out.mkdir(exist_ok=True)
(out / "scene.bin.gz").write_bytes(gzip.compress(np.array([len(meta)], "<u4").tobytes() + meta + body, 9, mtime=0))

slices = volume[::STEP]
for i in range(0, len(slices), COLUMNS):
    row = np.zeros((volume.shape[1], COLUMNS * volume.shape[2]))
    row[:, :len(slices[i:i + COLUMNS]) * volume.shape[2]] = np.concatenate(slices[i:i + COLUMNS], 1)
    Image.fromarray(np.rint(row * 255).astype(np.uint8)).save(out / f"slices-{i // COLUMNS}.webp", quality=93, method=6)
print(meta.decode(), *((f.name, f.stat().st_size) for f in sorted(out.iterdir())))
