// The CTGS scene on /projects/: every Gaussian drawn as an ellipsoid with WebGL and cut open by a plane, next to the CT slice there.
// Files come from tools/export_ctgs.py. Until the button is pressed the page shows stills, and nothing is loaded.
(function () {
  const board = document.querySelector('#ctgs-board');
  if (!board) return;
  const button = board.querySelector('.board__start');

  button.addEventListener('click', () => {
    button.disabled = true;
    board.dataset.state = 'loading';
    start().then(() => {
      button.remove();
      board.dataset.state = 'ready';
    }).catch(error => {
      console.error(error);
      board.dataset.state = 'error';
      button.disabled = false;
    });
  });

  async function start() {
    const canvas = document.createElement('canvas');   // everything is drawn here, then copied to the visible canvases
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
    if (!gl || !gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) throw new Error('WebGL 2 is not available');

    // ── Files ──
    const get = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${r.status} ${url}`); return r; };
    const sheet = new Image();
    sheet.src = '/static/ctgs/slices.webp';
    const [packed] = await Promise.all([get('/static/ctgs/bunny.bin.gz'), sheet.decode()]);
    const file = new Uint8Array(await new Response(packed.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    const from = 4 + new DataView(file.buffer).getUint32(0, true);
    const { count, bulk, size, step, columns, sigma, top, air } = JSON.parse(new TextDecoder().decode(file.subarray(4, from)));
    const PLANE = [0, 2, 4, 1, 3, 5, 8, 9, 10, 11, 6, 12, 13, 14, 15], STRIDE = 16;   // where each plane of the file goes in a Gaussian's 16 bytes
    const packedScene = new Uint8Array(STRIDE * count);
    PLANE.forEach((to, k) => { for (let i = 0, a = from + k * count; i < count; i++) packedScene[STRIDE * i + to] = file[a + i]; });

    // ── WebGL ──
    function program(vertex, fragment) {
      const p = gl.createProgram();
      for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, `#version 300 es\nprecision highp float;\n${source}`);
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
    const solid = program(`${GAUSSIAN} uniform mat3 view; uniform vec2 scale; uniform vec3 middle; uniform float first;
      out vec3 local; out float height, depth; flat out vec3 along, skin; flat out mat3 back; flat out float rise, lift;
      void main() {
        mat3 r = turned(), a = view * r;
        vec3 s = sigmas() * REACH, p = place * ${LONG}.0, q = view * (p - middle);
        mat3 d = mat3(a[0] * s.x, a[1] * s.y, a[2] * s.z), o = mat3(r[0] * s.x, r[1] * s.y, r[2] * s.z);
        vec2 w = corner() * vec2(reach(d, 0), reach(d, 1));
        local = (vec3(w, 0) * a) / s; along = (vec3(0, 0, 1) * a) / s;
        back = mat3(a[0] / s.x, a[1] / s.y, a[2] / s.z);
        height = p.z + dot(vec3(view[2].xy, 0), vec3(w, 0)); rise = view[2].z; depth = q.z;
        bool inner = first + float(gl_InstanceID) < ${bulk}.0;
        lift = inner ? 0.0 : 3.0;   // voxels: the skin is drawn over the Bulk Gaussians that reach through it
        skin = inner ? vec3(0.35, 0.49, 0.71) * (0.96 + 0.08 * fract(float(gl_InstanceID) * 0.618034)) : vec3(0.76, 0.84, 0.93);
        gl_Position = p.z - reach(o, 2) > cut ? vec4(2, 2, 2, 1) : vec4((q.xy + w) * scale, 0, 1);
      }`, `in vec3 local; in float height, depth; flat in vec3 along, skin; flat in mat3 back; flat in float rise, lift; uniform float cut; out vec4 color;
      void main() {
        float a = dot(along, along), b = dot(local, along), c = dot(local, local) - 1.0, h = b * b - a * c;
        if (h < 0.0) discard;
        h = sqrt(h);
        float t = (h - b) / a, far = (-h - b) / a, plane = (cut - height) / rise;
        bool face = false;
        if (abs(rise) < 1e-4) { if (height > cut) discard; }
        else if (rise > 0.0) { if (plane < far) discard; if (plane < t) { t = plane; face = true; } }
        else if (plane > t) discard;
        vec3 u = local + t * along, n = normalize(back * u);
        float light = 0.42 + 0.50 * max(dot(n, normalize(vec3(-0.45, 0.65, 0.75))), 0.0) + 0.14 * max(n.z, 0.0), q = dot(u, u);
        color = vec4(face ? skin * (1.02 - 0.08 * q) : skin * light, 1);
        gl_FragDepth = 0.5 - (depth + t + (face ? 3.0 - q : lift)) / ${(4 * LONG).toFixed(1)};   // on the cut face the nearest Gaussian wins
      }`);

    // The method's own readout on the plane: the mean attenuation of the bulk Gaussians there, weighted by opacity and distance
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
    gl.bufferData(gl.ARRAY_BUFFER, packedScene, gl.STATIC_DRAW);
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
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, sheet);
    const model = texture(), target = gl.createFramebuffer(), fine = [2 * size[0], 2 * size[1]];   // 2 x 2 samples per voxel
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, ...fine);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, model, 0);

    const out = name => board.querySelector(`[data-draw=${name}]`);
    function fit(c) {
      const r = Math.min(2, window.devicePixelRatio || 1), w = Math.round(c.clientWidth * r), h = Math.round(c.clientHeight * r);
      if (c.width !== w || c.height !== h) Object.assign(c, { width: w, height: h });
      if (canvas.width < w || canvas.height < h) Object.assign(canvas, { width: Math.max(canvas.width, w), height: Math.max(canvas.height, h) });
      return [w, h];
    }
    const copy = (c, w, h) => c.getContext('2d').drawImage(canvas, 0, canvas.height - h, w, h, 0, 0, w, h);

    // ── Board ──
    const slider = board.querySelector('[type=range]'), stage = board.querySelector('.board__stage');
    const LAYERS = { both: [0, count], surface: [bulk, count - bulk], bulk: [0, bulk] };
    let az = +board.dataset.az, tilt = +board.dataset.tilt, asked = 0, playing = 0;

    function draw() {
      asked = 0;
      const cut = size[2] - slider.value, z = Math.min(Math.floor((size[2] - 1) / step) * step, Math.round(cut / step) * step);
      const [w, h] = fit(out('main')), zoom = 1.86 / LONG / Math.max(1, 1.05 * h / w);
      const [c, s, d, e] = [Math.cos(az), Math.sin(az), Math.cos(tilt), Math.sin(tilt)];
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, w, h);
      gl.enable(gl.DEPTH_TEST);
      gl.clearColor(0.914, 0.929, 0.949, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(solid.p);
      gl.uniformMatrix3fv(solid.at.view, false, [c, s * e, -s * d, 0, d, e, s, -c * e, c * d]);
      gl.uniform2f(solid.at.scale, zoom * h / w, zoom);
      gl.uniform3f(solid.at.middle, ...size.map(x => (x - 1) / 2));
      gl.uniform1f(solid.at.cut, cut);
      const [first, n] = LAYERS[board.querySelector('[name=ctgs-show]:checked').value];
      gl.uniform1f(solid.at.first, first);
      gaussians(first, n);
      gl.disable(gl.DEPTH_TEST);
      copy(out('main'), w, h);

      gl.bindFramebuffer(gl.FRAMEBUFFER, target);
      gl.viewport(0, 0, ...fine);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(readout.p);
      gl.uniform1f(readout.at.cut, z);
      gaussians(0, bulk);
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.useProgram(film.p);
      gl.bindVertexArray(none);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, model);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, scan);
      gl.uniform1i(film.at.model, 1);
      gl.uniform2f(film.at.tile, z / step % columns, Math.floor(z / step / columns));
      ['scan', 'recon', 'diff'].forEach((name, show) => {
        const [w, h] = fit(out(name));
        gl.viewport(0, 0, w, h);
        gl.uniform1i(film.at.show, show);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        copy(out(name), w, h);
      });
      board.querySelector('output').textContent = Math.round(slider.value);
    }
    const redraw = () => { if (!asked) asked = requestAnimationFrame(draw); };

    const stop = () => { cancelAnimationFrame(playing); playing = 0; };
    const turn = (x, y) => { az += x; tilt = Math.min(1.4, Math.max(-1.4, tilt + y)); redraw(); };
    stage.addEventListener('pointerdown', event => stage.setPointerCapture(event.pointerId));
    stage.addEventListener('pointermove', event => { if (stage.hasPointerCapture(event.pointerId)) turn(event.movementX * 0.008, event.movementY * 0.008); });
    stage.addEventListener('keydown', event => {
      const move = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[event.key];
      if (move) { event.preventDefault(); turn(...move); }
    });
    slider.addEventListener('input', () => { stop(); redraw(); });
    board.querySelectorAll('[name=ctgs-show]').forEach(x => { x.disabled = false; x.addEventListener('change', redraw); });
    window.addEventListener('resize', redraw);
    slider.disabled = false;
    stage.tabIndex = 0;
    draw();
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const home = +slider.value, begin = performance.now();   // once: the cut closes and opens again
    const tick = now => {
      const t = Math.min(1, Math.max(0, now - begin) / 4000);
      slider.value = home * (1 + Math.cos(2 * Math.PI * t)) / 2;
      redraw();
      playing = t < 1 ? requestAnimationFrame(tick) : 0;
    };
    playing = requestAnimationFrame(tick);
  }
})();
