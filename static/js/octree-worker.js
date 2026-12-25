// Decodes a stored octree (typed_octree_bfs_v6, flattened by tools/export_octree.py) and evaluates slices of it.
// The file is the reconstruction itself: 48^3 root cells, up to 4 splits, leaves that are constant, trilinear or a
// plane step. Coordinates are (z, y, x) in cells of the finest level, 768 per axis.
const N = 768, ROOT = 48, Q = 0.002;
const VOXELS = [790, 999, 999];   // the scan's grid, spanned by the same cube
const COUNT = [1, 8, 2];            // stored values per leaf type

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
  const corner = new Uint32Array(leaves), info = new Uint8Array(leaves);  // corner = z << 20 | y << 10 | x; info = level << 2 | type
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
        else { corner[n] = c; info[n++] = l << 2; }
      }
    }
    parents = next;
  }

  // Values: every root cell has a base code and a bit width; the offsets are grouped by width, in leaf order.
  // They stay 16-bit codes, a step's packed plane behind its two values: a phone keeps 27 MB of the large file instead of 55
  const first = new Uint32Array(leaves);
  const blockOf = c => ((c >> 24) * ROOT + (c >> 14 & 63)) * ROOT + (c >> 4 & 63);
  const cursor = new Float64Array(17);
  const widthOf = b => widths[b >> 1] >> (b & 1) * 4 & 15;
  let total = 0;
  for (let i = 0; i < leaves; i++) {
    const t = types2[i >> 2] >> (i & 3) * 2 & 3, w = widthOf(blockOf(corner[i]));
    info[i] |= t;
    first[i] = total;
    total += t === 2 ? 4 : COUNT[t];
    cursor[w + 1] += COUNT[t] * w;
  }
  for (let b = 1; b <= 16; b++) cursor[b] += cursor[b - 1];
  const values = new Uint16Array(total);
  for (let i = 0, s = 0; i < leaves; i++) {
    const b = blockOf(corner[i]), w = widthOf(b), low = base[b], t = info[i] & 3, f = first[i];
    for (let k = 0; k < COUNT[t]; k++) {
      let code = 0;
      for (let j = 0; j < w; j++, cursor[w]++) code |= (bits[Math.floor(cursor[w] / 8)] >> cursor[w] % 8 & 1) << j;
      values[f + k] = low + code;
    }
    if (t === 2) { values[f + 2] = packed[s]; values[f + 3] = packed[s++] >>> 16; }
  }
  return { leaves, corner, info, first, values };
}

// Step plane into g: octahedral direction, offset, width
function plane(code, g) {
  const u = (code & 1023) / 1023 * 2 - 1, v = (code >>> 10 & 1023) / 1023 * 2 - 1, k = code >>> 28;
  const z = 1 - Math.abs(u) - Math.abs(v);
  const a = z < 0 ? (1 - Math.abs(v)) * (u >= 0 ? 1 : -1) : u, b = z < 0 ? (1 - Math.abs(u)) * (v >= 0 ? 1 : -1) : v;
  const r = Math.sqrt(a * a + b * b + z * z);
  g[0] = a / r; g[1] = b / r; g[2] = z / r;
  g[3] = ((code >>> 20 & 255) / 255 * 2 - 1) * 0.875;
  g[4] = k ? 2 ** ((k - 15) / 2) : 0;
}

// The leaves a slice cuts, kept for the next view of the same slice
function cutBy(t, Z) {
  if (t.Z !== Z) {
    t.Z = Z;
    t.cut = [];
    for (let i = 0; i < t.leaves; i++) {
      const cz = t.corner[i] >> 20;
      if (Z >= cz && Z < cz + (16 >> (t.info[i] >> 2))) t.cut.push(i);
    }
  }
  return t.cut;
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
  const V = t.values, g = new Float64Array(5);
  const sx = width / dx, sy = height / dy;                    // pixels per voxel
  for (const i of cutBy(t, Z)) {
    const c = t.corner[i], size = 16 >> (t.info[i] >> 2);
    const cy = c >> 10 & 1023, cx = c & 1023;
    const l = Math.max(0, Math.round((cx / toX - x0) * sx)), r = Math.min(width, Math.round(((cx + size) / toX - x0) * sx));
    const u = Math.max(0, Math.round((cy / toY - y0) * sy)), b = Math.min(height, Math.round(((cy + size) / toY - y0) * sy));
    if (l >= r || u >= b) continue;
    const type = t.info[i] & 3, tint = TINT[type], gap = cells && r - l > 3 * cells ? cells : 0;
    // What is the same for the whole leaf is worked out once: along z, then only y and x are left
    const f = t.first[i], a = (Z - (c >> 20)) / size;
    let mu = V[f] * Q, p = mu, q = 0, m = 0, n = 0, along = 0;
    if (type === 1) {
      p = (V[f] * (1 - a) + V[f + 4] * a) * Q; q = (V[f + 1] * (1 - a) + V[f + 5] * a) * Q;
      m = (V[f + 2] * (1 - a) + V[f + 6] * a) * Q; n = (V[f + 3] * (1 - a) + V[f + 7] * a) * Q;
    } else if (type === 2) {
      q = V[f + 1] * Q;
      plane((V[f + 2] | V[f + 3] << 16) >>> 0, g);
      along = (a - 0.5) * g[0] - g[3];
    }
    for (let row = u; row < b; row++) {
      for (let col = l; col < r; col++) {
        const o = (row * width + col) * 4;
        out[o + 3] = 255;
        if (row >= b - gap || col >= r - gap) { out.set(LINE, o); continue; }
        if (type) {
          const b = ((y0 + (row + 0.5) / sy) * toY - cy) / size, d = ((x0 + (col + 0.5) / sx) * toX - cx) / size;
          if (type === 1) mu = (p * (1 - d) + q * d) * (1 - b) + (m * (1 - d) + n * d) * b;
          else {
            const e = along + (b - 0.5) * g[1] + (d - 0.5) * g[2], H = g[4] > 0 ? 1 / (1 + Math.exp(-e / g[4])) : +(e > 0);
            mu = p * (1 - H) + q * H;
          }
        }
        const grey = Math.min(1, Math.max(0, (mu - AIR) / (DENSE - AIR)));
        if (cells) for (let k = 0; k < 3; k++) out[o + k] = LUT[k] + (tint[k] - LUT[k]) * Math.min(1, 0.12 + 1.9 * grey);
        else for (let k = 0; k < 3; k++) out[o + k] = LUT[Math.round(grey * 255) * 3 + k];
      }
    }
  }
  return out;
}

let open = {};   // only the file shown last is kept
if (typeof onmessage !== 'undefined') onmessage = async ({ data }) => {
  const { id, file, view } = data;
  try {
    if (open.file !== file) open = { file, tree: fetch(file).then(r => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }).then(decode) };
    const tree = await open.tree, pixels = view && draw(tree, view);
    postMessage({ id, pixels }, pixels ? [pixels.buffer] : []);
  } catch (error) {
    if (open.file === file) open = {};
    postMessage({ id, error: String(error) });
  }
};
