// The octree on the home page and on /projects/: every slice and zoom is evaluated from the stored file by octree-worker.js.
(function () {
  const board = document.querySelector('#octree-board'), hero = document.querySelector('.sweep--octree');
  if (!(board || hero) || !window.Worker) return;

  let worker, lastId = 0;
  const waiting = new Map();
  const ask = (file, view) => new Promise((resolve, reject) => {
    if (!worker) {
      worker = new Worker('/static/js/octree-worker.js');
      worker.onmessage = ({ data: { id, pixels, error } }) => {
        const { resolve, reject } = waiting.get(id);
        waiting.delete(id);
        if (error) reject(new Error(error)); else resolve(pixels);
      };
    }
    waiting.set(++lastId, { resolve, reject });
    worker.postMessage({ id: lastId, file, view });
  });

  // One round at a time; whatever changed meanwhile is picked up by the next round
  function latest(element, round) {
    let running = false, again = false;
    return async () => {
      again = true;
      if (running) return;
      running = true;
      try {
        while (again) {
          again = false;
          const slow = setTimeout(() => { element.dataset.state = 'loading'; }, 250);
          await round().finally(() => clearTimeout(slow));
          element.dataset.state = 'ready';
        }
      } catch (error) {
        console.error(error);
        element.dataset.state = 'error';
      }
      running = false;
    };
  }

  const ratio = () => Math.min(2, window.devicePixelRatio || 1);  // canvas pixels follow the screen, so leaves stay sharp
  // Fetch early when a mouse or the keyboard arrives; a finger may only be scrolling past
  const ahead = (element, fetch) => {
    element.addEventListener('pointerenter', event => { if (event.pointerType === 'mouse') fetch(); });
    element.addEventListener('focusin', fetch);
  };
  const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
  const numbers = (data, ...names) => Object.fromEntries(names.map(n => [n, +data[n]]));
  function paint(canvas, { width, height }, pixels) {
    Object.assign(canvas, { width, height });
    canvas.getContext('2d').putImageData(new ImageData(pixels, width, height), 0, 0);
  }

  // Home: the still pictures give way to drawn slices once the slice slider is used
  if (hero) {
    const { file } = hero.dataset, area = numbers(hero.dataset, 'y0', 'x0', 'dy', 'dx');
    const stage = hero.querySelector('.sweep__stage'), slider = hero.querySelector('.board__slice input');
    const layer = side => {
      const old = stage.querySelector(`.sweep__${side}`);
      if (old.tagName === 'CANVAS') return old;
      const canvas = Object.assign(document.createElement('canvas'), { className: old.className });
      old.replaceWith(canvas);
      return canvas;
    };
    const update = latest(hero, async () => {
      const scale = Math.max(stage.clientWidth / area.dx, stage.clientHeight / area.dy) * ratio();
      const view = { ...area, z: +slider.value, width: Math.round(area.dx * scale), height: Math.round(area.dy * scale) };
      const [recon, cells] = await Promise.all([ask(file, view), ask(file, { ...view, cells: 1 })]);
      paint(layer('left'), view, recon);
      paint(layer('right'), view, cells);
    });
    slider.addEventListener('input', () => { hero.querySelector('output').value = slider.value; update(); });
    ahead(slider, () => { ask(file).catch(() => {}); });
  }

  if (!board) return;
  const { y0, x0, dy, dx, zoom, ...at } = numbers(board.dataset, 'y0', 'x0', 'dy', 'dx', 'zoom', 'y', 'x');
  const stage = board.querySelector('.board__stage'), box = board.querySelector('.board__box');
  const slider = board.querySelector('[type=range]'), output = board.querySelector('output');
  const canvas = name => board.querySelector(`[data-draw=${name}]`);
  const chosen = name => board.querySelector(`[name=octree-${name}]:checked`).value;
  const fit = name => { const c = canvas(name); return { width: Math.round(c.clientWidth * ratio()), height: Math.round(c.clientHeight * ratio()) }; };

  const scans = new Map();   // the last few slices; one takes 2.7 MB once decoded
  function scan(z) {
    const found = scans.get(z) ?? new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => { scans.delete(z); reject(new Error(img.src)); };
      img.src = `/static/octree/ct/${z}.webp`;
    });
    scans.delete(z);
    scans.set(z, found);
    if (scans.size > 8) scans.delete(scans.keys().next().value);
    return found;
  }

  // A picture is worked out again only if its own view changed: moving the box leaves the whole slice as it is
  const shown = {};
  async function picture(name, file, view) {
    const key = JSON.stringify([file, view]);
    if (shown[name] === key) return () => {};
    const pixels = await ask(file, view);
    return () => { shown[name] = key; paint(canvas(name), view, pixels); };
  }

  const redraw = latest(board, async () => {
    const file = chosen('run'), z = +slider.value, whole = { z, y0, x0, dy, dx, ...fit('main'), cells: chosen('show') === 'cells' && 1 };
    const near = { z, y0: at.y - zoom / 2, x0: at.x - zoom / 2, dy: zoom, dx: zoom, ...fit('recon') };
    const leaves = { ...near, ...fit('cells'), cells: Math.round(ratio()) };
    const [img, ...pictures] = await Promise.all([scan(z), picture('main', file, whole), picture('recon', file, near), picture('cells', file, leaves)]);
    pictures.forEach(put => put());
    const c = Object.assign(canvas('scan'), { width: near.width, height: near.height }).getContext('2d');
    c.imageSmoothingEnabled = false;   // show the voxels as they are
    c.drawImage(img, near.x0 - x0, near.y0 - y0, zoom, zoom, 0, 0, near.width, near.height);
    board.querySelectorAll('[data-run]').forEach(el => { el.hidden = el.dataset.run !== file; });
  });

  let used = false;   // until then the page shows stills, and nothing is fetched
  function place() {
    at.y = clamp(at.y, y0 + zoom / 2, y0 + dy - zoom / 2);
    at.x = clamp(at.x, x0 + zoom / 2, x0 + dx - zoom / 2);
    box.style.left = `${(at.x - zoom / 2 - x0) / dx * 100}%`;
    box.style.top = `${(at.y - zoom / 2 - y0) / dy * 100}%`;
    box.style.width = `${zoom / dx * 100}%`;
    output.value = slider.value;
    if (used) redraw();
  }

  function update() { used = true; place(); }

  function follow(event) {
    const r = stage.getBoundingClientRect();
    at.x = x0 + (event.clientX - r.left) / r.width * dx;
    at.y = y0 + (event.clientY - r.top) / r.height * dy;
    update();
  }
  stage.addEventListener('pointerdown', event => { stage.setPointerCapture(event.pointerId); if (event.pointerType === 'mouse') follow(event); });
  stage.addEventListener('click', event => { if (event.detail) follow(event); });   // a tap; a finger that scrolls the page never gets here
  stage.addEventListener('pointermove', event => { if (stage.hasPointerCapture(event.pointerId)) follow(event); });
  box.addEventListener('keydown', event => {
    const move = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, -8], ArrowDown: [0, 8] }[event.key];
    if (!move) return;
    event.preventDefault();
    at.x += move[0];
    at.y += move[1];
    update();
  });
  board.addEventListener('input', update);
  // Scrubbing: fetch the scan's next slices on both sides
  const beside = () => {
    for (const k of [-2, 2, -1, 1]) {
      const z = +slider.value + k * slider.step;
      if (z >= slider.min && z <= slider.max) scan(z).catch(() => {});
    }
  };
  slider.addEventListener('input', beside);
  ahead(slider, beside);
  ahead(board, () => { ask(chosen('run')).catch(() => {}); });

  new ResizeObserver(place).observe(stage);   // also places the box at first; not the window: a phone resizes that whenever its address bar moves
})();
