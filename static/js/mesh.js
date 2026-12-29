// The mesh fit on /projects/: recorded steps (tools/export_mesh.py) drawn with WebGL, next to the X-ray views they were fitted to.
// Until Start is pressed the page shows stills, and nothing is loaded.
(function () {
  const board = document.querySelector('#mesh-board');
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
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl || !gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) throw new Error('WebGL 2 is not available');

    const life = new AbortController(), { signal } = life;   // ends when the view closes, and its listeners with it
    const TILE = 216, DU = 4 / 384, HALF = 1.25, VIEWS = 10, ROW = 5;   // detector tile, its cell, vertex range, measured views and how many in a row (as in export_mesh.py)
    const AZ = 0.4 * Math.PI, TILT = 0.3;   // starting view, as in the stills: along a measured one

    // ── File ──
    async function load(name) {
      const get = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${r.status} ${url}`); return r; };
      const sheet = new Image();
      sheet.src = `/static/mesh/${name}.webp`;
      const [packed] = await Promise.all([get(`/static/mesh/${name}.bin.gz`), sheet.decode()]);
      const bytes = new Uint8Array(await new Response(packed.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
      let at = 4 + new DataView(bytes.buffer).getUint32(0, true);
      const { frames, top } = JSON.parse(new TextDecoder().decode(bytes.subarray(4, at)));
      const column = n => {   // three byte planes of zigzag deltas
        const out = new Int32Array(n);
        for (let i = 0, sum = 0; i < n; i++) {
          const z = bytes[at + i] | bytes[at + n + i] << 8 | bytes[at + 2 * n + i] << 16;
          out[i] = sum += z & 1 ? -(z + 1 >> 1) : z >> 1;
        }
        at += 3 * n;
        return out;
      };
      let faces;
      for (const f of frames) {
        if (f.new) {
          const [a, b, c] = [column(f.f), column(f.f), column(f.f)];
          faces = new Uint32Array(3 * f.f);
          for (let i = 0; i < f.f; i++) { faces[3 * i] = a[i]; faces[3 * i + 1] = a[i] + b[i]; faces[3 * i + 2] = a[i] + c[i]; }
        }
        f.faces = faces;
        f.xyz = [column(f.v), column(f.v), column(f.v)];
      }
      const views = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, views);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, sheet);
      smooth();
      // every frame next to the one it moves into, all sent to the GPU once
      const total = frames.reduce((n, f) => n + f.faces.length, 0), out = new Uint16Array(6 * total);
      let o = 0;
      frames.forEach((f, i) => {
        const next = frames[i + 1], to = next && next.faces === f.faces ? next : f;
        f.first = o / 6;
        for (const v of f.faces) for (const { xyz } of [f, to]) { out[o++] = xyz[0][v]; out[o++] = xyz[1][v]; out[o++] = xyz[2][v]; }
      });
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, out, gl.STATIC_DRAW);
      for (const f of frames) { f.count = f.faces.length; f.xyz = f.faces = null; }   // on the GPU now
      return { frames, top, views };
    }

    // ── WebGL ──
    function smooth() {
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
    }
    function program(vertex, fragment) {
      const p = gl.createProgram();
      for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, `#version 300 es\nprecision highp float;\n${source}`);
        gl.compileShader(s);
        gl.attachShader(p, s);
      }
      gl.bindAttribLocation(p, 0, 'a');
      gl.bindAttribLocation(p, 1, 'b');
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'shader');
      const at = {};
      for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i--;) { const { name } = gl.getActiveUniform(p, i); at[name] = gl.getUniformLocation(p, name); }
      return { p, at };
    }

    // x runs along the detector, y up, z towards the viewer; the scanner turns about y
    const TURN = `in vec3 a, b; uniform float t; uniform vec2 az, tilt, scale, shift; out vec3 q, edge;
      vec3 turn(vec3 a) { vec3 b = vec3(a.x * az.x + a.y * az.y, a.z, a.x * az.y - a.y * az.x);
        return vec3(b.x, b.y * tilt.x - b.z * tilt.y, b.y * tilt.y + b.z * tilt.x); }
      void main() { q = turn(mix(a, b, t) * ${2 * HALF * 65535 / 16383} - ${HALF}); int i = gl_VertexID % 3; edge = vec3(i == 0, i == 1, i == 2);
        gl_Position = vec4(q.xy * scale + shift, -q.z * 0.4, 1); }`;
    const solid = program(TURN, `in vec3 q, edge; out vec4 color;
      void main() {
        vec3 n = normalize(cross(dFdx(q), dFdy(q))) * (gl_FrontFacing ? 1.0 : -1.0), wide = fwidth(edge);
        float light = 0.30 + 0.62 * max(dot(n, normalize(vec3(-0.45, 0.65, 0.75))), 0.0) + 0.16 * max(n.z, 0.0);
        vec3 c = mix(vec3(0.20, 0.29, 0.42), vec3(0.70, 0.79, 0.90), light);
        vec3 e = smoothstep(vec3(0.0), wide * 1.1, edge);
        float line = (1.0 - min(e.x, min(e.y, e.z))) * clamp(1.0 - 3.0 * max(wide.x, max(wide.y, wide.z)), 0.0, 1.0);   // fades out where triangles get tiny
        color = vec4(mix(c, vec3(0.16, 0.25, 0.38), 0.55 * line), 1);
      }`);
    const depth = program(TURN, `in vec3 q, edge; out vec4 color;   // summed over all faces: the length of material along each ray
      void main() { color = vec4(gl_FrontFacing ? q.z : -q.z, 0, 0, 1); }`);
    const film = program(`out vec2 uv; void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0; gl_Position = vec4(uv * 2.0 - 1.0, 0, 1); }`,
      `in vec2 uv; uniform sampler2D scan, model; uniform vec2 tile; uniform float flip, top; uniform int show; out vec4 color;
      const vec3 A = vec3(0.914, 0.929, 0.949), B = vec3(0.745, 0.808, 0.886), C = vec3(0.439, 0.561, 0.737), D = vec3(0.118, 0.196, 0.322);
      void main() {
        float u = flip > 0.5 ? 1.0 - uv.x + 1.0 / ${TILE}.0 : uv.x;                 // the view from behind is the mirror image, about cell ${TILE / 2}
        float s = texture(scan, (tile + clamp(vec2(u, 1.0 - uv.y), 0.003, 0.997)) / vec2(${ROW}, ${VIEWS / ROW})).r, m = texture(model, uv).r / top;
        float g = clamp(show == 0 ? s : show == 1 ? m : 5.0 * abs(m - s), 0.0, 1.0);
        color = vec4(g < 0.25 ? mix(A, B, g * 4.0) : g < 0.5 ? mix(B, C, g * 4.0 - 1.0) : mix(C, D, g * 2.0 - 1.0), 1);
      }`);

    const buffer = gl.createBuffer(), mesh = gl.createVertexArray(), none = gl.createVertexArray();
    gl.bindVertexArray(mesh);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    for (const i of [0, 1]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.UNSIGNED_SHORT, true, 12, 6 * i); }
    const model = gl.createTexture(), target = gl.createFramebuffer(), FINE = 2 * TILE;   // 2 x 2 samples per detector cell
    gl.bindTexture(gl.TEXTURE_2D, model);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, FINE, FINE);
    smooth();
    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, model, 0);

    let now, part = 0;   // the frame on screen, and how far it is on its way to the next
    const cs = a => [Math.cos(a), Math.sin(a)];
    function drawMesh({ p, at }, az, tilt, scale, shift) {
      gl.useProgram(p);
      gl.bindVertexArray(mesh);
      gl.uniform2fv(at.az, cs(az));
      gl.uniform2fv(at.tilt, cs(tilt));
      gl.uniform2fv(at.scale, scale);
      gl.uniform2fv(at.shift, shift);
      gl.uniform1f(at.t, part);
      gl.drawArrays(gl.TRIANGLES, now.first, now.count);
    }
    const out = name => board.querySelector(`[data-draw=${name}]`);
    function size(c) {
      const r = Math.min(2, window.devicePixelRatio || 1), w = Math.round(c.clientWidth * r), h = Math.round(c.clientHeight * r);
      if (c.width !== w || c.height !== h) Object.assign(c, { width: w, height: h });
      if (canvas.width < w || canvas.height < h) Object.assign(canvas, { width: Math.max(canvas.width, w), height: Math.max(canvas.height, h) });
      return [w, h];
    }
    const copy = (c, w, h) => c.getContext('2d').drawImage(canvas, 0, canvas.height - h, w, h, 0, 0, w, h);

    // ── Board ──
    const slider = board.querySelector('[type=range]'), stage = board.querySelector('.board__stage'), again = board.querySelector('.board__again');
    const say = (name, text) => { board.querySelector(`[data-is=${name}]`).textContent = text; };
    const first = ['step', 'error', 'faces'].map(name => [name, board.querySelector(`[data-is=${name}]`).textContent]);
    let az = AZ, tilt = TILT, playing = 0, asked = 0, shown = '';

    function draw() {
      asked = 0;
      if (signal.aborted) return;
      const last = shape.frames.length - 1, x = +slider.value;
      let i = last;
      while (shape.frames[i].at > x) i--;
      const f = now = shape.frames[i], next = shape.frames[Math.min(last, i + 1)];
      part = i < last ? (x - f.at) / (next.at - f.at) : 0;
      const between = name => f[name] + part * (next[name] - f[name]);

      const [w, h] = size(out('main')), zoom = 0.84 / Math.max(1, 1.05 * h / w);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, w, h);
      gl.enable(gl.DEPTH_TEST);
      gl.clearColor(0.914, 0.929, 0.949, 1);
      const paint = alpha => {
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        drawMesh(solid, az, tilt, [zoom * h / w, zoom], [0, 0]);
        out('main').getContext('2d').globalAlpha = alpha;
        copy(out('main'), w, h);
      };
      paint(1);
      const old = shape.frames.find(g => g.at === f.at), fade = old !== f ? 1 - (x - f.at) / 0.02 : 0;
      if (fade > 0) {   // new triangles on the same shape: the old ones fade out over them
        const p = part;
        now = old; part = 0;
        paint(fade);
        now = f; part = p;
      }
      gl.disable(gl.DEPTH_TEST);

      say('step', `${Math.round(between('step'))} / ${shape.frames[last].step}`);
      say('error', `${between('error').toFixed(2)}%`);
      say('faces', f.f.toLocaleString('en'));

      const k = ((Math.round(az / Math.PI * VIEWS) % (2 * VIEWS)) + 2 * VIEWS) % (2 * VIEWS), view = k % VIEWS;   // nearest measured view
      const still = `${k} ${x} ${out('scan').clientWidth}`;
      if (shown === still) return;   // turned by less than one view
      shown = still;
      gl.bindFramebuffer(gl.FRAMEBUFFER, target);
      gl.viewport(0, 0, FINE, FINE);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      drawMesh(depth, k * Math.PI / VIEWS, 0, [2 / (TILE * DU), 2 / (TILE * DU)], [1 / TILE, 1 / TILE]);
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.useProgram(film.p);
      gl.bindVertexArray(none);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, model);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, shape.views);
      gl.uniform1i(film.at.model, 1);
      gl.uniform2f(film.at.tile, view % ROW, Math.floor(view / ROW));
      gl.uniform1f(film.at.flip, k >= VIEWS ? 1 : 0);
      gl.uniform1f(film.at.top, shape.top);
      ['scan', 'mesh', 'diff'].forEach((name, show) => {
        const [w, h] = size(out(name));
        gl.viewport(0, 0, w, h);
        gl.uniform1i(film.at.show, show);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        copy(out(name), w, h);
      });
    }
    const redraw = () => { if (!asked) asked = requestAnimationFrame(draw); };

    function stop() { cancelAnimationFrame(playing); playing = 0; }
    function run() {
      stop();
      const start = performance.now(), length = 8000;
      const tick = now => {
        const t = Math.min(1, Math.max(0, now - start) / length);
        slider.value = t;
        redraw();
        playing = t < 1 ? requestAnimationFrame(tick) : 0;
      };
      tick(start);
    }

    const shape = await load('rocker');
    const turn = (x, y) => { az -= x; tilt = Math.min(1.4, Math.max(-1.4, tilt + y)); redraw(); };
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
    again.addEventListener('click', run, { signal });
    slider.disabled = again.hidden = false;
    stage.tabIndex = 0;

    // Closed by the other view, or by the phone (it takes the memory of a page in the background): back to the stills and the button
    function close() {
      if (signal.aborted) return;
      life.abort();
      stop();
      watch.disconnect();
      board.querySelectorAll('canvas').forEach(c => { c.width = c.height = 0; });
      slider.value = 0;
      for (const [name, text] of first) say(name, text);
      slider.disabled = again.hidden = true;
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
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { slider.value = 1; redraw(); } else run();
  }
})();
