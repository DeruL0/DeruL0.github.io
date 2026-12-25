// The octree on the home page and on /projects/: every slice and zoom is evaluated from the stored file by octree-worker.js.
(function () {
  const board = document.querySelector('#octree-board'), hero = document.querySelector('.sweep--octree');
  if (!(board || hero) || !window.Worker || !window.IntersectionObserver) return;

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
    for (const type of ['pointerenter', 'focus']) slider.addEventListener(type, () => { ask(file).catch(() => {}); }, { once: true });
  }

  if (!board) return;
  const { y0, x0, dy, dx, zoom, ...at } = numbers(board.dataset, 'y0', 'x0', 'dy', 'dx', 'zoom', 'y', 'x');
  const stage = board.querySelector('.board__stage'), box = board.querySelector('.board__box');
  const slider = board.querySelector('[type=range]'), output = board.querySelector('output');
  const canvas = name => board.querySelector(`[data-draw=${name}]`);
  const chosen = name => board.querySelector(`[name=octree-${name}]:checked`).value;
  const fit = name => { const c = canvas(name); return { width: Math.round(c.clientWidth * ratio()), height: Math.round(c.clientHeight * ratio()) }; };

  const scans = {};
  const scan = z => scans[z] ??= new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => { delete scans[z]; reject(new Error(img.src)); };
    img.src = `/static/octree/ct/${z}.webp`;
  });

  const redraw = latest(board, async () => {
    const file = chosen('run'), z = +slider.value, whole = { z, y0, x0, dy, dx, ...fit('main'), cells: chosen('show') === 'cells' && 1 };
    const near = { z, y0: at.y - zoom / 2, x0: at.x - zoom / 2, dy: zoom, dx: zoom, ...fit('recon') };
    const leaves = { ...near, ...fit('cells'), cells: Math.round(ratio()) };
    const [main, recon, cells, img] = await Promise.all([ask(file, whole), ask(file, near), ask(file, leaves), scan(z)]);
    paint(canvas('main'), whole, main);
    paint(canvas('recon'), near, recon);
    paint(canvas('cells'), leaves, cells);
    const c = Object.assign(canvas('scan'), { width: near.width, height: near.height }).getContext('2d');
    c.imageSmoothingEnabled = false;   // show the voxels as they are
    c.drawImage(img, near.x0 - x0, near.y0 - y0, zoom, zoom, 0, 0, near.width, near.height);
    board.querySelectorAll('[data-run]').forEach(el => { el.hidden = el.dataset.run !== file; });
  });

  let near = false;   // nothing is fetched until the board is near the screen
  function update() {
    at.y = clamp(at.y, y0 + zoom / 2, y0 + dy - zoom / 2);
    at.x = clamp(at.x, x0 + zoom / 2, x0 + dx - zoom / 2);
    box.style.left = `${(at.x - zoom / 2 - x0) / dx * 100}%`;
    box.style.top = `${(at.y - zoom / 2 - y0) / dy * 100}%`;
    box.style.width = `${zoom / dx * 100}%`;
    output.value = slider.value;
    if (near) redraw();
  }

  function follow(event) {
    const r = stage.getBoundingClientRect();
    at.x = x0 + (event.clientX - r.left) / r.width * dx;
    at.y = y0 + (event.clientY - r.top) / r.height * dy;
    update();
  }
  stage.addEventListener('pointerdown', event => { stage.setPointerCapture(event.pointerId); follow(event); });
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
  window.addEventListener('resize', update);
  // About to scrub: fetch the scan's slices ahead (1.3 MB)
  for (const type of ['pointerenter', 'focus']) slider.addEventListener(type, () => {
    for (let z = +slider.min; z <= +slider.max; z += +slider.step) scan(z).catch(() => {});
  }, { once: true });

  update();
  new IntersectionObserver((entries, observer) => {
    if (!entries.some(e => e.isIntersecting)) return;
    observer.disconnect();
    near = true;
    update();
  }, { rootMargin: '300px' }).observe(board);
})();
