"""Files behind the mesh view on /projects/ (static/mesh/):

    python tools/export_mesh.py CASE FIT.npz

FIT.npz is a recorded fit (made in the project's own folder): y the measured views at 18-degree steps, top the largest value without noise,
and frames step[i], error[i], V{i}, F{i}, two per round: before and after its vertex steps, with the same triangles.
CASE.bin.gz: uint32 header length, JSON header, then per connectivity the faces and per frame the vertices, both as byte
planes of zigzag deltas; static/js/mesh.js reads it.  CASE.webp: the measured views, tiles of 216 px, 5 in a row."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BITS, HALF, TILE, ROW = 14, 1.25, 216, 5      # vertices on a 2^14 grid over [-1.25, 1.25]


def planes(a):
    """Integers -> zigzag deltas along axis 0, low bytes of each column then high bytes, which gzip packs well."""
    d = np.diff(a.astype(np.int64), axis=0, prepend=0)
    z = np.where(d < 0, -2 * d - 1, 2 * d)
    assert z.max() < 1 << 24
    return b"".join((z[:, c] >> s & 255).astype(np.uint8).tobytes() for c in range(a.shape[1]) for s in (0, 8, 16))


def sort(V, F):
    """Vertices along a Morton curve, faces by first vertex: neighbours get near numbers.  Returns the vertex order and the new faces."""
    q = np.clip((V + HALF) / (2 * HALF) * 1023, 0, 1023).astype(np.int64)
    order = np.argsort(sum((q[:, c] >> b & 1) << 3 * b + c for b in range(10) for c in range(3)), kind="stable")
    rank = np.empty(len(V), np.int64)
    rank[order] = np.arange(len(V))
    G = rank[F]
    G = np.stack([G[np.arange(len(G)), (G.argmin(1) + k) % 3] for k in range(3)], 1)
    return order, G[np.lexsort((G[:, 1], G[:, 0]))]


case, d = sys.argv[1], np.load(sys.argv[2])
step, error, last = d["step"], d["error"], len(d["step"]) - 2
rounds, seen = [], np.inf
for i in range(0, len(step), 2):              # leave out rounds that change nothing one could see, but not the last
    if error[i + 1] < 0.99 * seen or i == last:
        rounds.append(i)
        seen = error[i + 1]
# A round takes the root of its mean move, so the small late ones are not over at once.  The next round starts at the same time with new
# triangles on the same shape; the page fades them in.
length = [max(np.linalg.norm(d[f"V{i + 1}"] - d[f"V{i}"], axis=1).mean(), 0.01) ** 0.5 for i in rounds]
at = np.r_[0, np.cumsum(length)] / sum(length)
head, body = [], []
for r, i in enumerate(rounds):
    order, G = sort(d[f"V{i}"], d[f"F{i}"].astype(np.int64))
    body.append(planes(np.column_stack([G[:, 0], G[:, 1] - G[:, 0], G[:, 2] - G[:, 0]])))
    for k in (0, 1):
        V = d[f"V{i + k}"].astype(np.float64)
        assert np.abs(V).max() < HALF
        body.append(planes(np.rint((V[order] + HALF) / (2 * HALF) * (2 ** BITS - 1))))
        head.append(dict(step=int(step[i + k]), v=len(V), f=len(G), new=k == 0, error=round(100 * float(error[i + k]), 3), at=round(float(at[r + k]), 5)))
    print(head[-1])
top, lo = float(d["top"]), (d["y"].shape[1] - TILE) // 2
meta = json.dumps(dict(frames=head, top=top)).encode()
out = Path(__file__).resolve().parents[1] / "static/mesh"
(out / f"{case}.bin.gz").write_bytes(gzip.compress(np.array([len(meta)], "<u4").tobytes() + meta + b"".join(body), 9, mtime=0))
p = d["y"][:, lo:lo + TILE, lo:lo + TILE][:, ::-1]                            # rows top to bottom
p = np.rint(np.clip(p / top, 0, 1) * 255).astype(np.uint8)
sheet = p.reshape(-1, ROW, TILE, TILE).transpose(0, 2, 1, 3).reshape(-1, ROW * TILE)
Image.fromarray(sheet).save(out / f"{case}.webp", quality=85, method=6)
print(case, len(head), "frames", (out / f"{case}.bin.gz").stat().st_size, (out / f"{case}.webp").stat().st_size)
