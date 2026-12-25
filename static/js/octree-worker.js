// Decodes a stored octree (typed_octree_bfs_v6, flattened by tools/export_octree.py) and evaluates slices of it.
// The file is the reconstruction itself: 48^3 root cells, up to 4 splits, leaves that are constant, trilinear or a
// plane step. Coordinates are (z, y, x) in cells of the finest level, 768 per axis.
const N = 768, ROOT = 48, Q = 0.002;
const VOXELS = [790, 999, 999];   // the scan's grid, spanned by the same cube
const COUNT = [1, 8, 2];            // stored values per leaf type
const trees = {};

function decode(buffer) {
  const [leaves, steps, maskCount] = new Uint32Array(buffer, 0, 3);
  let at = 12;
  const take = (Type, n) => { const a = new Type(buffer, at, n); at += a.byteLength; return a; };
  const packed = take(Uint32Array, steps);
  const base = take(Uint16Array, ROOT ** 3);
  const widths = take(Uint8Array, ROOT ** 3 / 2);
  const rootBits = take(Uint8Array, ROOT ** 3 / 8);
  const masks = take(Uint8Array, maskCount);
  const types2 = take(Uint8Array, Math.ceil(leaves / 4));
  const bits = new Uint8Array(buffer, at);

  // Structure, breadth first: positions are not stored, they follow from the order
  const corner = new Uint32Array(leaves), level = new Uint8Array(leaves);  // corner = z << 20 | y << 10 | x
  let n = 0, used = 0, parents = [];
  for (let i = 0; i < ROOT ** 3; i++) {
    const c = ((i / (ROOT * ROOT) | 0) << 24) | ((i / ROOT | 0) % ROOT << 14) | (i % ROOT << 4);
    if (rootBits[i >> 3] >> (7 - (i & 7)) & 1) parents.push(c);
    else corner[n++] = c;
  }
  for (let l = 1; parents.length; l++) {
    const size = 16 >> l, next = [];
    for (const p of parents) {
      const mask = masks[used++];
      for (let j = 0; j < 8; j++) {
        const c = p + ((j >> 2) * size << 20) + ((j >> 1 & 1) * size << 10) + (j & 1) * size;
        if (mask >> j & 1) next.push(c);
        else { corner[n] = c; level[n++] = l; }
      }
    }
    parents = next;
  }

  // Values: every root cell has a base code and a bit width; the offsets are grouped by width, in leaf order
  const type = new Uint8Array(leaves), first = new Uint32Array(leaves), block = new Uint32Array(leaves);
  const cursor = new Float64Array(17);
  const widthOf = b => widths[b >> 1] >> (b & 1) * 4 & 15;
  let total = 0;
  for (let i = 0; i < leaves; i++) {
    const c = corner[i], t = types2[i >> 2] >> (i & 3) * 2 & 3;
    type[i] = t;
    first[i] = total;
    total += COUNT[t];
    block[i] = ((c >> 24) * ROOT + (c >> 14 & 63)) * ROOT + (c >> 4 & 63);
    cursor[widthOf(block[i]) + 1] += COUNT[t] * widthOf(block[i]);
  }
  for (let b = 1; b <= 16; b++) cursor[b] += cursor[b - 1];
  const values = new Float32Array(total);
  for (let i = 0, v = 0; i < leaves; i++) {
    const w = widthOf(block[i]), low = base[block[i]];
    for (let k = COUNT[type[i]]; k--;) {
      let code = 0;
      for (let b = 0; b < w; b++, cursor[w]++) code |= (bits[Math.floor(cursor[w] / 8)] >> cursor[w] % 8 & 1) << b;
      values[v++] = (low + code) * Q;
    }
  }

  // Step planes: octahedral direction, offset, width
  const plane = new Float32Array(steps * 5), planeOf = new Uint32Array(leaves);
  for (let i = 0, s = 0; i < leaves; i++) if (type[i] === 2) planeOf[i] = 5 * s++;
  for (let s = 0; s < steps; s++) {
    const g = packed[s], u = (g & 1023) / 1023 * 2 - 1, v = (g >>> 10 & 1023) / 1023 * 2 - 1, k = g >>> 28;
    const z = 1 - Math.abs(u) - Math.abs(v), sign = a => a >= 0 ? 1 : -1;
    const a = z < 0 ? (1 - Math.abs(v)) * sign(u) : u, b = z < 0 ? (1 - Math.abs(u)) * sign(v) : v;
    const r = Math.hypot(a, b, z);
    plane.set([a / r, b / r, z / r, ((g >>> 20 & 255) / 255 * 2 - 1) * 0.875, k ? 2 ** ((k - 15) / 2) : 0], 5 * s);
  }
  return { leaves, corner, level, type, first, values, plane, planeOf };
}

function evaluate(t, i, z, y, x) {
  const v = t.values, f = t.first[i];
  if (t.type[i] === 0) return v[f];
  const c = t.corner[i], size = 16 >> t.level[i];
  const a = (z - (c >> 20)) / size, b = (y - (c >> 10 & 1023)) / size, d = (x - (c & 1023)) / size;
  if (t.type[i] === 1) {
    const mix = o => (v[o] * (1 - d) + v[o + 1] * d) * (1 - b) + (v[o + 2] * (1 - d) + v[o + 3] * d) * b;
    return mix(f) * (1 - a) + mix(f + 4) * a;
  }
  const p = t.planeOf[i], g = t.plane;
  const s = (a - 0.5) * g[p] + (b - 0.5) * g[p + 1] + (d - 0.5) * g[p + 2] - g[p + 3], w = g[p + 4];
  const H = w > 0 ? 1 / (1 + Math.exp(-s / w)) : +(s > 0);
  return v[f] * (1 - H) + v[f + 1] * H;
}

// Colours. Attenuation runs from paper through the steel blue of the mesh render to navy; everything below AIR
// (air and its streaks) is plain paper. tools/export_octree.py colours the scan the same way.
const AIR = 0.12, DENSE = 0.75;
const RAMP = [[0, 233, 237, 242], [0.25, 190, 206, 226], [0.5, 112, 143, 188], [1, 30, 50, 82]];
const LINE = [214, 222, 232];                                       // between leaves
const TINT = [[126, 155, 198], [184, 203, 226], [38, 62, 100]];     // constant, trilinear, step: .octree__key in site.css
const LUT = Uint8Array.from({ length: 768 }, (_, i) => {
  const g = Math.floor(i / 3) / 255, k = RAMP.findIndex(s => s[0] >= g) || 1, [p, q] = [RAMP[k - 1], RAMP[k]];
  return Math.round(p[i % 3 + 1] + (q[i % 3 + 1] - p[i % 3 + 1]) * (g - p[0]) / (q[0] - p[0]));
});

// One z slice of the box [y0, y0 + dy) x [x0, x0 + dx) in voxels: x runs right, y runs down.
// `cells` colours every leaf by type, faintly in air, with a line of that many pixels between leaves large enough to spare it.
function draw(t, { z, y0, x0, dy, dx, width, height, cells }) {
  const out = new Uint8ClampedArray(width * height * 4);
  const Z = (z + 0.5) / VOXELS[0] * N, toY = N / VOXELS[1], toX = N / VOXELS[2];
  const sx = width / dx, sy = height / dy;                    // pixels per voxel
  for (let i = 0; i < t.leaves; i++) {
    const c = t.corner[i], size = 16 >> t.level[i], cz = c >> 20;
    if (Z < cz || Z >= cz + size) continue;
    const cy = c >> 10 & 1023, cx = c & 1023;
    const l = Math.max(0, Math.round((cx / toX - x0) * sx)), r = Math.min(width, Math.round(((cx + size) / toX - x0) * sx));
    const u = Math.max(0, Math.round((cy / toY - y0) * sy)), b = Math.min(height, Math.round(((cy + size) / toY - y0) * sy));
    const tint = TINT[t.type[i]], gap = cells && r - l > 3 * cells ? cells : 0;
    for (let row = u; row < b; row++) {
      for (let col = l; col < r; col++) {
        const o = (row * width + col) * 4;
        out[o + 3] = 255;
        if (row >= b - gap || col >= r - gap) { out.set(LINE, o); continue; }
        const mu = evaluate(t, i, Z, (y0 + (row + 0.5) / sy) * toY, (x0 + (col + 0.5) / sx) * toX);
        const g = Math.min(1, Math.max(0, (mu - AIR) / (DENSE - AIR)));
        if (cells) for (let k = 0; k < 3; k++) out[o + k] = LUT[k] + (tint[k] - LUT[k]) * Math.min(1, 0.12 + 1.9 * g);
        else for (let k = 0; k < 3; k++) out[o + k] = LUT[Math.round(g * 255) * 3 + k];
      }
    }
  }
  return out;
}

if (typeof onmessage !== 'undefined') onmessage = async ({ data }) => {
  const { id, file, view } = data;
  try {
    trees[file] ??= fetch(file).then(r => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }).then(decode);
    const pixels = view && draw(await trees[file], view);
    await trees[file];
    postMessage({ id, pixels }, pixels ? [pixels.buffer] : []);
  } catch (error) {
    delete trees[file];
    postMessage({ id, error: String(error) });
  }
};
