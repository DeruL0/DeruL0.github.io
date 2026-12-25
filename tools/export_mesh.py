"""Files behind the mesh view on /projects/ (static/mesh/), in three steps for CASE (the page uses rocker):

    python -B tools/export_mesh.py record CASE PROJECT WORK    # fit from a ball (seed 0) and keep the mesh along the way, minutes on a GPU
    python -B tools/export_mesh.py score CASE PROJECT WORK     # topology and surface error of every kept mesh
    python tools/export_mesh.py pack CASE - WORK               # write CASE.bin.gz and CASE.webp

PROJECT is the projection-to-mesh folder (only read), WORK any scratch folder.  Run one at a time: each needs a few GB.
CASE.bin.gz: uint32 header length, JSON header, then per connectivity the faces and per frame the vertices, both as byte
planes of zigzag deltas; static/js/mesh.js reads it.  CASE.webp: the 60 measured views, 10 x 6 tiles of 216 px, 3 degrees apart."""
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

stage, case, project, work = sys.argv[1:]
work = Path(work)
if stage != "pack":
    import torch
    sys.path.insert(0, project + "/algorithm")
    from wft import data3d
    assert (data3d.SYN / f"{case}.npz").exists()   # loading would otherwise write into the project
    vol, proj = data3d.load(case)


def record():
    from wft import fit3d as f3
    from wft.init3d import sphere_init
    dev, real_quad = f3.DEV, f3.quad
    cfg = f3.make_cfg(case)              # from a ball, with the full schedule
    init = sphere_init(1.0, cfg["sub0"], 0)     # just around the part (the default 1.5 leaves the pictures)
    frames, n = [], 0

    def quad(V, F, h):
        nonlocal n
        if torch.is_grad_enabled():      # one call per Adam step, 100 steps per round
            r, k = divmod(n, 100)
            if k in ((0, 4, 8, 14, 22, 35, 55, 75) if r < 8 else (0,)):
                frames.append((n, V.detach().clone(), F))
            n += 1
        return real_quad(V, F, h)
    f3.quad = quad
    t = time.time()
    V, F, _, _ = f3.fit3d(proj, init, cfg, log=lambda h: print(h, flush=True))
    t = time.time() - t
    frames.append((n, V, F))
    out = dict(steps=n, seconds=t, frame_steps=[s for s, *_ in frames])
    for i, (_, v, f) in enumerate(frames):
        out[f"V{i}"], out[f"F{i}"] = v.cpu().numpy(), f.cpu().numpy().astype(np.int32)
    lo = 384 // 2 - 108                  # 216 of the 384 detector cells: about [-1.125, 1.125]
    np.savez(work / f"{case}.npz", proj=proj[::2, lo:lo + 216, lo:lo + 216], **out)


def score():
    """As wft.metrics3d.evaluate, on fewer points while the mesh is still far off (the search is very slow there)."""
    from scipy.spatial import cKDTree
    from wft.metrics3d import betti, diagonal, lattice, sample_surface, surface_points, winding_lattice
    d, ax, dg, gp, rows = np.load(work / f"{case}.npz"), lattice(vol), diagonal(vol), surface_points(vol), []
    some = gp[np.random.default_rng(0).permutation(len(gp))[:50_000]]
    sets = (cKDTree(some), some, 50_000), (cKDTree(gp), gp, 400_000)
    for i, s in enumerate(d["frame_steps"]):
        V, F = torch.tensor(d[f"V{i}"], device="cuda"), torch.tensor(d[f"F{i}"], device="cuda").long()
        error = None
        for tree, points, n in sets:
            if error is None or error < 0.005:
                S = sample_surface(V, F, n, torch.Generator(device="cuda").manual_seed(0)).cpu().double().numpy()
                error = (tree.query(S, workers=6)[0].mean() + cKDTree(S).query(points, workers=6)[0].mean()) / 2 / dg
        rows.append(dict(step=int(s), faces=len(F), chamfer=float(error), betti=[int(b) for b in betti(winding_lattice(V, F, ax).cpu().numpy() > 0)]))
    (work / f"{case}.json").write_text(json.dumps(rows))


BITS, HALF = 14, 1.25                    # vertices on a 2^14 grid over [-1.25, 1.25]
# Shown on the page.  Every remeshing first shrinks a coarse mesh a little; those steps are left out, or the shape would twitch,
# and so is 75, where the ball has all but stopped.
STEPS = 0, 4, 8, 14, 22, 35, 55, 108, 114, 122, 135, 175, 375, 404, 408, 414, 422, 435, 455, 475, 575, 775, 900, 1300, 1600


def nearest(P, V, F):
    """The closest point to each P on the mesh (V, F), among the triangles with the nearest centres."""
    from scipy.spatial import cKDTree
    T = V[F]
    a, b, c = np.moveaxis(T[cKDTree(T.mean(1)).query(P, min(len(F), 160 if len(F) < 2000 else 24))[1]], 2, 0)
    p = P[:, None]
    n = np.cross(b - a, c - a)
    nn = (n * n).sum(-1, keepdims=True) + 1e-30
    flat = p - ((p - a) * n).sum(-1, keepdims=True) / nn * n
    inside = np.all([(np.cross(v - u, flat - u) * n).sum(-1) >= 0 for u, v in ((a, b), (b, c), (c, a))], 0)
    options = [np.where(inside[..., None], flat, a)]
    for u, v in ((a, b), (b, c), (c, a)):
        e = v - u
        options.append(u + np.clip(((p - u) * e).sum(-1, keepdims=True) / ((e * e).sum(-1, keepdims=True) + 1e-30), 0, 1) * e)
    q = np.concatenate(options, 1)
    return q[np.arange(len(P)), ((q - p) ** 2).sum(-1).argmin(1)]


def keys(d, rows):
    """The shown steps as (row, V, F, time).  Where the triangles change, the finer of the two meshes is laid onto the other
    and moves between them, so the picture never has to hold and jump."""
    out, t = [], 0.0
    for i, r in enumerate(rows):
        if r["step"] not in STEPS:
            continue
        V, F = d[f"V{i}"].astype(np.float64), d[f"F{i}"].astype(np.int64)
        if out:
            r0, V0, F0, _ = out[-1]
            if np.array_equal(F, F0):
                move = np.linalg.norm(V - V0, axis=1).mean()
            elif len(F0) > len(F):
                W = nearest(V0, V, F)
                move = np.linalg.norm(W - V0, axis=1).mean()
            else:
                W = nearest(V, V0, F0)
                move = np.linalg.norm(V - W, axis=1).mean()
            before, t = t, t + max(move, 0.015) ** 0.5      # small moves get a little more time than their share
            print(f"{r0['step']:5d} -> {r['step']:5d}  move {move:.4f}  time {t - before:.3f}")
            if not np.array_equal(F, F0):
                out.append((r, W, F0, t) if len(F0) > len(F) else (r0, W, F, before))
        out.append((r, V, F, t))
    return [(r, V, F, k / t) for r, V, F, k in out]


def planes(a):
    """Integers -> zigzag deltas along axis 0, low bytes of each column then high bytes, which gzip packs well."""
    d = np.diff(a.astype(np.int64), axis=0, prepend=0)
    z = np.where(d < 0, -2 * d - 1, 2 * d)
    assert z.max() < 1 << 24
    return b"".join((z[:, c] >> s & 255).astype(np.uint8).tobytes() for c in range(a.shape[1]) for s in (0, 8, 16))


def pack():
    from PIL import Image
    d, rows, body, head, last = np.load(work / f"{case}.npz"), json.loads((work / f"{case}.json").read_text()), [], [], None
    for r, V, F, t in keys(d, rows):
        new = last is None or not np.array_equal(F, last)
        if new:
            q = np.clip((V + HALF) / (2 * HALF) * 1023, 0, 1023).astype(np.int64)      # vertices along a Morton curve, faces by first vertex
            key = sum((q[:, c] >> b & 1) << 3 * b + c for b in range(10) for c in range(3))
            order = np.argsort(key, kind="stable")
            rank = np.empty(len(V), np.int64)
            rank[order] = np.arange(len(V))
            G = rank[F]
            first = G.argmin(1)
            G = np.stack([G[np.arange(len(G)), (first + k) % 3] for k in range(3)], 1)
            G = G[np.lexsort((G[:, 1], G[:, 0]))]
            body.append(planes(np.column_stack([G[:, 0], G[:, 1] - G[:, 0], G[:, 2] - G[:, 0]])))
            last = F
        assert np.abs(V).max() < HALF
        body.append(planes(np.rint((V[order] + HALF) / (2 * HALF) * (2 ** BITS - 1))))
        head.append(dict(step=r["step"], v=len(V), f=len(F), new=new, error=round(100 * r["chamfer"], 3), at=round(t, 5)))
    top = float(d["proj"].max())
    meta = json.dumps(dict(frames=head, top=top)).encode()
    out = Path(__file__).resolve().parents[1] / "static/mesh"
    out.mkdir(exist_ok=True)
    (out / f"{case}.bin.gz").write_bytes(gzip.compress(np.array([len(meta)], "<u4").tobytes() + meta + b"".join(body), 9, mtime=0))
    p = np.rint(d["proj"][:, ::-1] / top * 255).astype(np.uint8)                      # rows top to bottom
    sheet = p.reshape(6, 10, 216, 216).transpose(0, 2, 1, 3).reshape(6 * 216, 10 * 216)
    Image.fromarray(sheet).save(out / f"{case}.webp", quality=92, method=6)
    print(case, len(head), "frames", (out / f"{case}.bin.gz").stat().st_size, (out / f"{case}.webp").stat().st_size)


dict(record=record, score=score, pack=pack)[stage]()
