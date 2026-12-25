// The CTGS scene on /projects/: the Gaussians drawn with WebGL as smooth surfaces and cut open by a plane, next to the CT slice there.
// Files come from tools/export_ctgs.py. Until the button is pressed the page shows stills, and nothing is loaded.
(function () {
  const board = document.querySelector('#ctgs-board');
  if (!board) return;
  const button = board.querySelector('.board__start');

  button.addEventListener('click', () => {
    document.dispatchEvent(new Event('board:open'));   // the other 3D view closes: a phone may not have the memory for both
    button.disabled = true;
    board.dataset.state = 'loading';
    start().then(() => {
      button.hidden = true;
      board.dataset.state = 'ready';
    }).catch(error => {
      console.error(error);
      board.dataset.state = 'error';
      button.disabled = false;
    });
  });

  async function start() {
    const canvas = document.createElement('canvas');   // everything is drawn here, then copied to the visible canvases
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false });
    if (!gl || !gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) throw new Error('WebGL 2 is not available');

    const life = new AbortController(), { signal } = life;   // ends when the view closes, and its listeners with it

    // ── Files ──
    const strips = Array.from({ length: board.dataset.files }, (_, i) => Object.assign(new Image(), { src: `/static/ctgs/slices-${i}.webp` }));
    const get = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${r.status} ${url}`); return r; };
    const STRIDE = 16;   // bytes per Gaussian on the GPU
    const packed = await get('/static/ctgs/scene.bin.gz');
    const { gaussianData, count, bulk, size, step, columns, sigma, top, air } = unpack(await new Response(packed.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    function unpack(buffer) {
      const file = new Uint8Array(buffer), from = 4 + new DataView(buffer).getUint32(0, true);
      const head = JSON.parse(new TextDecoder().decode(file.subarray(4, from))), n = head.count;
      const out = new Uint8Array(STRIDE * n), places = new Uint16Array(out.buffer);
      for (let k = 0; k < 3; k++) for (let i = 0, a = from + k * n, at = 0; i < n; i++) {   // positions: zigzag differences
        const z = file[a + i] | file[a + 3 * n + i] << 8;
        at += z >> 1 ^ -(z & 1);
        places[STRIDE / 2 * i + k] = Math.min(8 * at, 65535);
      }
      [8, 9, 10, 11, 6, 12, 13, 14, 15].forEach((to, k) => { for (let i = 0, a = from + (6 + k) * n; i < n; i++) out[STRIDE * i + to] = file[a + i]; });
      for (let i = 0; i < out.length; i += STRIDE) out[i + 9] += out[i + 8];
      return { ...head, gaussianData: { bytes: out } };
    }

    // ── WebGL ──
    const LAMP = `const vec3 BLUE = vec3(0.35, 0.49, 0.71), LAMP = normalize(vec3(-0.45, 0.65, 0.75));
      float LIGHT(vec3 n) { return 0.44 + 0.50 * max(dot(n, LAMP), 0.0) + 0.12 * max(n.z, 0.0); }\n`;
    function program(vertex, fragment) {
      const p = gl.createProgram();
      for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, `#version 300 es\nprecision highp float;\nprecision highp sampler2D;\n${LAMP}${source}`);
        gl.compileShader(s);
        gl.attachShader(p, s);
      }
      ['place', 'shape', 'quat', 'value'].forEach((name, i) => gl.bindAttribLocation(p, i, name));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'shader');
      const at = {};
      for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i--;) { const { name } = gl.getActiveUniform(p, i); at[name] = gl.getUniformLocation(p, name); }
      return { p, at };
    }

    // Positions and lengths are in voxels; x right, y up, z towards the viewer. A Gaussian ends at two sigma, as in the method.
    const LONG = Math.max(...size), REACH = 2;
    const GAUSSIAN = `in vec3 place; in vec4 shape, quat; in float value; uniform float cut;
      const float REACH = ${REACH}.0;
      mat3 turned() { vec4 q = normalize(quat); float r = q.x, x = q.y, y = q.z, z = q.w;
        return mat3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y),
                    2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x),
                    2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y)); }
      vec3 sigmas() { return exp(${sigma[0].toFixed(4)} + shape.xyz * ${(sigma[1] - sigma[0]).toFixed(4)}); }
      vec2 corner() { return vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0; }
      float reach(mat3 a, int row) { return length(vec3(a[0][row], a[1][row], a[2][row])); }`;

    // The ray through each pixel meets the ellipsoid exactly; where the plane cuts it, the cut face is shown.
    // What is not cut gets alpha 0 here and its light later, from the normals blended below.
    const DEEP = (4 * LONG).toFixed(1);
    const vertex = `${GAUSSIAN} uniform mat3 view; uniform vec2 scale; uniform vec3 middle; uniform float first; uniform vec2 grow; uniform bool both;   // grow: size against two sigma, Surface and Bulk
      out vec3 local; out float height, depth; flat out vec3 along, skin, axis; flat out mat3 back; uniform sampler2D deep; flat out float rise, bulk;
      void main() {
        mat3 r = turned(), a = view * r;
        bool inner = first + float(gl_InstanceID) < ${bulk}.0;
        vec3 s = sigmas() * REACH * (inner ? vec3(grow.y) : vec3(grow.x, grow.x, 1)), p = place * ${LONG}.0, q = view * (p - middle);
        mat3 d = mat3(a[0] * s.x, a[1] * s.y, a[2] * s.z), o = mat3(r[0] * s.x, r[1] * s.y, r[2] * s.z);
        vec2 w = corner() * vec2(reach(d, 0), reach(d, 1));
        local = (vec3(w, 0) * a) / s; along = (vec3(0, 0, 1) * a) / s;
        back = mat3(a[0] / s.x, a[1] / s.y, a[2] / s.z);
        axis = a[2];   // the thin axis of a Surface Gaussian points out of the material
        height = p.z + dot(vec3(view[2].xy, 0), vec3(w, 0)); rise = view[2].z; depth = q.z;
        bulk = float(inner);
        skin = inner && !both ? BLUE : vec3(0.76, 0.84, 0.93);
        gl_Position = p.z - reach(o, 2) > cut ? vec4(2, 2, 2, 1) : vec4((q.xy + w) * scale, 0, 1);
        if (grow.y > 1.0) {   // blending normals: leave out what lies well behind the visible surface
          ivec2 room = textureSize(deep, 0), at = clamp(ivec2((q.xy * scale * 0.5 + 0.5) * vec2(room)), ivec2(0), room - 1);
          if ((0.5 - texelFetch(deep, at, 0).r) * ${DEEP} > q.z + reach(d, 2) + 8.0) gl_Position = vec4(2, 2, 2, 1);
        }
      }`;
    const solid = program(vertex, `in vec3 local; in float height, depth; flat in vec3 along, skin; flat in float rise, bulk; uniform float cut; uniform bool both; out vec4 color;
      void main() {
        float a = dot(along, along), b = dot(local, along), c = dot(local, local) - 1.0, h = b * b - a * c;
        if (h < 0.0) discard;
        h = sqrt(h);
        float t = (h - b) / a, far = (-h - b) / a, plane = (cut - height) / rise;
        bool face = false;
        if (abs(rise) < 1e-4) { if (height > cut) discard; }
        else if (rise > 0.0) { if (plane < far) discard; if (plane < t) { t = plane; face = true; } }
        else if (plane > t) discard;
        vec3 u = local + t * along;
        float q = dot(u, u);
        if (bulk == 0.0 && face) { if (both) discard; face = false; }   // the skin has no thickness to show
        color = face ? vec4(BLUE, 1) : vec4(skin, 0);
        gl_FragDepth = 0.5 - (depth + t + (face ? 5.0 - q : 0.0)) / ${DEEP};   // on the cut face the nearest Gaussian wins
      }`);

    // One continuous surface: the normals of the Gaussians that lie at the visible depth, weighted by distance, then lit once
    const normals = program(vertex, `in vec3 local; in float height, depth; flat in vec3 along, axis; flat in mat3 back; flat in float rise, bulk; uniform float cut; uniform vec2 grow; uniform sampler2D deep; out vec4 color;
      void main() {
        float a = dot(along, along), b = dot(local, along), h = b * b - a * (dot(local, local) - 1.0);
        if (h < 0.0) discard;
        bool inner = bulk > 0.0;
        float t = (inner ? sqrt(h) - b : -b) / a, there = inner ? t / grow.y : t;   // Bulk: its near side; Surface: the middle of the disc
        if (height + rise * there > cut + 1.0 || abs((0.5 - texelFetch(deep, ivec2(gl_FragCoord.xy), 0).r) * ${DEEP} - depth - there) > 4.0) discard;
        vec3 u = local + t * along;
        float w = inner ? h / a : 1.0 - min(dot(u.xy, u.xy), 1.0);
        color = vec4(inner ? normalize(back * u) : axis, 1) * (w * w + 1e-3);
      }`);
    const shade = program(`void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0, 1); }`,
      `uniform sampler2D paint, bent; out vec4 color;
      void main() {
        ivec2 at = ivec2(gl_FragCoord.xy);
        color = texelFetch(paint, at, 0);
        if (color.a > 0.5) return;
        vec4 sum = texelFetch(bent, at, 0);
        if (sum.a == 0.0) { color = vec4(BLUE, 1); return; }   // a dent in the cut face
        vec3 n = normalize(sum.xyz);
        if (n.z < 0.0) n = -n;   // the inside of the skin, when it is shown alone
        color = vec4(color.rgb * LIGHT(n) + 0.10 * pow(max(dot(n, normalize(LAMP + vec3(0, 0, 1))), 0.0), 24.0), 1);
      }`);

    // The density on the plane: the mean attenuation of the Gaussians there, Surface and Bulk alike, weighted by opacity and distance
    const readout = program(`${GAUSSIAN} out vec3 local; flat out vec2 weight;
      void main() {
        mat3 r = turned(); vec3 s = sigmas(), p = place * ${LONG}.0;
        mat3 o = mat3(r[0] * s.x, r[1] * s.y, r[2] * s.z);
        vec2 w = corner() * vec2(reach(o, 0), reach(o, 1)) * REACH;
        local = (vec3(w, cut - p.z) * r) / s;
        weight = vec2(value * ${top.toFixed(4)}, 1) * shape.w;
        gl_Position = abs(cut - p.z) > REACH * reach(o, 2) ? vec4(2, 2, 2, 1) : vec4((p.xy + w + 0.5) / vec2(${size[0]}, ${size[1]}) * 2.0 - 1.0, 0, 1);
      }`, `in vec3 local; flat in vec2 weight; out vec4 color;
      void main() { float q = dot(local, local); if (q > REACH2) discard; color = vec4(weight * exp(-0.5 * q), 0, 1); }`.replace('REACH2', `${REACH * REACH}.0`));
    const film = program(`out vec2 uv; void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0; gl_Position = vec4(uv * 2.0 - 1.0, 0, 1); }`,
      `in vec2 uv; uniform sampler2D scan, model; uniform vec2 tile; uniform int show; out vec4 color;
      const vec2 SIZE = vec2(${size[0]}, ${size[1]});
      const vec3 A = vec3(0.914, 0.929, 0.949), B = vec3(0.745, 0.808, 0.886), C = vec3(0.439, 0.561, 0.737), D = vec3(0.118, 0.196, 0.322);
      void main() {
        float s = texture(scan, (tile * SIZE + clamp(uv * SIZE, vec2(0.5), SIZE - 0.5)) / vec2(textureSize(scan, 0))).r;
        vec2 m = texture(model, uv).rg;
        float v = m.g > 1e-4 ? m.r / m.g : ${air.toFixed(4)};
        float g = clamp(show == 2 ? 5.0 * abs(v - s) : ((show == 0 ? s : v) - ${air.toFixed(4)}) * 1.25, 0.0, 1.0);
        color = vec4(g < 0.25 ? mix(A, B, g * 4.0) : g < 0.5 ? mix(B, C, g * 4.0 - 1.0) : mix(C, D, g * 2.0 - 1.0), 1);
      }`);

    const scene = gl.createVertexArray(), none = gl.createVertexArray();
    gl.bindVertexArray(scene);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, gaussianData.bytes, gl.STATIC_DRAW);
    gaussianData.bytes = null;   // on the GPU now
    for (const i of [0, 1, 2, 3]) { gl.enableVertexAttribArray(i); gl.vertexAttribDivisor(i, 1); }
    function gaussians(first, n) {
      gl.bindVertexArray(scene);
      [[3, gl.UNSIGNED_SHORT, 0], [4, gl.UNSIGNED_BYTE, 8], [4, gl.BYTE, 12], [1, gl.UNSIGNED_BYTE, 6]]
        .forEach(([k, type, at], i) => gl.vertexAttribPointer(i, k, type, true, STRIDE, STRIDE * first + at));
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
    }
    function texture() {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      return t;
    }
    const scan = texture();
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8, columns * size[0], Math.ceil(Math.ceil(size[2] / step) / columns) * size[1]);
    for (let row = 0; strips.length; row++) {   // decoded one at a time: together they would take 55 MB
      const strip = strips.shift();
      await strip.decode();
      gl.bindTexture(gl.TEXTURE_2D, scan);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, row * size[1], gl.RED, gl.UNSIGNED_BYTE, strip);
    }
    const model = texture(), target = gl.createFramebuffer(), fine = [2 * size[0], 2 * size[1]];   // 2 x 2 samples per voxel
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, ...fine);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, model, 0);

    // Buffers of the main view: colour with depth, and the blended normals
    const paint = texture(), deep = texture(), bent = texture(), first = gl.createFramebuffer(), second = gl.createFramebuffer();
    let room = '';
    function layers(w, h) {
      if (room === (room = `${w} ${h}`)) return;
      const make = (t, inner, format, type) => {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, format, type, null);
        for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
      };
      make(paint, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      make(deep, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT);
      make(bent, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
      gl.bindFramebuffer(gl.FRAMEBUFFER, first);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, paint, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, deep, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, second);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bent, 0);
    }
    const use = (unit, t) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); };

    const out = name => board.querySelector(`[data-draw=${name}]`);
    function fit(c, r = Math.min(2, window.devicePixelRatio || 1)) {
      const w = Math.round(c.clientWidth * r), h = Math.round(c.clientHeight * r);
      if (c.width !== w || c.height !== h) Object.assign(c, { width: w, height: h });
      if (canvas.width < w || canvas.height < h) Object.assign(canvas, { width: Math.max(canvas.width, w), height: Math.max(canvas.height, h) });
      return [w, h];
    }
    const copy = (c, w, h) => c.getContext('2d').drawImage(canvas, 0, canvas.height - h, w, h, 0, 0, w, h);

    // ── Board ──
    const slider = board.querySelector('[type=range]'), stage = board.querySelector('.board__stage');
    const LAYERS = { both: [0, count], surface: [bulk, count - bulk], bulk: [0, bulk] };
    let az = +board.dataset.az, tilt = +board.dataset.tilt, asked = 0, playing = 0, shown = '';
    let last = 0, gap = 0, coarse = false, rest = 0;

    // On a slow device the main picture is drawn at half the resolution while it moves, and sharp again once it rests
    function draw(now) {
      asked = 0;
      if (signal.aborted) return;
      if (now - last < 250) gap = 0.8 * gap + 0.2 * (now - last);
      last = now;
      coarse ||= gap > 40;
      clearTimeout(rest);
      if (coarse && now) rest = setTimeout(draw, 200);
      const cut = size[2] - slider.value, z = Math.min(Math.floor((size[2] - 1) / step) * step, Math.round(cut / step) * step);
      const [w, h] = fit(out('main'), coarse && now ? 1 : 2), zoom = 1.76 / LONG / Math.max(1, 1.05 * h / w);
      const [c, s, d, e] = [Math.cos(az), Math.sin(az), Math.cos(tilt), Math.sin(tilt)];
      const [from, n] = LAYERS[board.querySelector('[name=ctgs-show]:checked').value];
      const both = n === count;   // then the Bulk Gaussians give the outline, the Surface Gaussians colour and light
      const pass = ({ p, at }, grow, start, n) => {   // grow: Surface, Bulk
        gl.useProgram(p);
        gl.uniformMatrix3fv(at.view, false, [c, s * e, -s * d, 0, d, e, s, -c * e, c * d]);
        gl.uniform2f(at.scale, zoom * h / w, zoom);
        gl.uniform3f(at.middle, ...size.map(x => (x - 1) / 2));
        gl.uniform1f(at.cut, cut);
        gl.uniform2f(at.grow, ...grow);
        gl.uniform1f(at.first, start);
        gl.uniform1i(at.both, both);
        gaussians(start, n);
      };
      gl.activeTexture(gl.TEXTURE0);
      layers(w, h);
      use(0, scan);   // not the depth that is being written
      gl.viewport(0, 0, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, first);
      gl.enable(gl.DEPTH_TEST);
      gl.clearColor(0.914, 0.929, 0.949, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      pass(solid, [both ? 0.8 : 1.15, 1], from, n);
      gl.disable(gl.DEPTH_TEST);

      gl.bindFramebuffer(gl.FRAMEBUFFER, second);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      use(0, deep);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      pass(normals, [2, 2], ...n === bulk ? LAYERS.bulk : LAYERS.surface);
      gl.disable(gl.BLEND);

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.useProgram(shade.p);
      gl.bindVertexArray(none);
      use(0, paint); use(1, bent);
      gl.uniform1i(shade.at.bent, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      copy(out('main'), w, h);
      board.querySelector('output').textContent = Math.round(slider.value);
      const still = `${z} ${out('scan').clientWidth}`;
      if (shown === still) return;   // turning the model does not change the slices
      shown = still;

      gl.bindFramebuffer(gl.FRAMEBUFFER, target);
      gl.viewport(0, 0, ...fine);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(readout.p);
      gl.uniform1f(readout.at.cut, z);
      gaussians(0, count);
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.useProgram(film.p);
      gl.bindVertexArray(none);
      use(1, model); use(0, scan);
      gl.uniform1i(film.at.model, 1);
      gl.uniform2f(film.at.tile, z / step % columns, Math.floor(z / step / columns));
      ['scan', 'recon', 'diff'].forEach((name, show) => {
        const [w, h] = fit(out(name));
        gl.viewport(0, 0, w, h);
        gl.uniform1i(film.at.show, show);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        copy(out(name), w, h);
      });
    }
    const redraw = () => { if (!asked) asked = requestAnimationFrame(draw); };

    const stop = () => { cancelAnimationFrame(playing); playing = 0; };
    const turn = (x, y) => { az += x; tilt = Math.min(1.4, Math.max(-1.4, tilt + y)); redraw(); };
    let held = null;   // where the pointer was; movementX is not reliable for touch
    stage.addEventListener('pointerdown', event => { stage.setPointerCapture(event.pointerId); held = event; }, { signal });
    stage.addEventListener('pointermove', event => {
      if (!held || held.pointerId !== event.pointerId || !stage.hasPointerCapture(event.pointerId)) return;
      turn((event.clientX - held.clientX) * 0.008, (event.clientY - held.clientY) * 0.008);
      held = event;
    }, { signal });
    stage.addEventListener('keydown', event => {
      const move = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[event.key];
      if (move) { event.preventDefault(); turn(...move); }
    }, { signal });
    slider.addEventListener('input', () => { stop(); redraw(); }, { signal });
    board.querySelectorAll('[name=ctgs-show]').forEach(x => { x.disabled = false; x.addEventListener('change', redraw, { signal }); });
    slider.disabled = false;
    stage.tabIndex = 0;
    const home = +slider.value;

    // Closed by the other view, or by the phone (it takes the memory of a page in the background): back to the stills and the button
    function close() {
      if (signal.aborted) return;
      life.abort();
      stop();
      clearTimeout(rest);
      watch.disconnect();
      board.querySelectorAll('canvas').forEach(c => { c.width = c.height = 0; });
      slider.value = home;
      board.querySelector('output').textContent = home;
      board.querySelectorAll('[name=ctgs-show]').forEach((x, i) => { x.checked = !i; x.disabled = true; });
      slider.disabled = true;
      stage.removeAttribute('tabindex');
      delete board.dataset.state;
      button.hidden = button.disabled = false;
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
    canvas.addEventListener('webglcontextlost', close);
    document.addEventListener('board:open', close, { signal });
    const watch = new ResizeObserver(redraw);
    watch.observe(stage);
    if (gl.isContextLost()) throw new Error('context lost');
    draw(0);
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const begin = performance.now();   // once: the cut closes and opens again
    const tick = now => {
      const t = Math.min(1, Math.max(0, now - begin) / 4000);
      slider.value = home * (1 + Math.cos(2 * Math.PI * t)) / 2;
      redraw();
      playing = t < 1 ? requestAnimationFrame(tick) : 0;
    };
    playing = requestAnimationFrame(tick);
  }
})();
