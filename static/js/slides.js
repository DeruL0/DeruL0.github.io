// The sideways row on /projects/. The browser does the sliding (scroll snap: swipe, trackpad, #links);
// this adds the arrows and the count, and keeps the row as tall as the project shown.
(function () {
  const row = document.querySelector('.slides'), pager = document.querySelector('.pager');
  const slides = [...row.children], buttons = pager.querySelectorAll('button'), count = pager.querySelector('b');
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const step = () => slides[1].offsetLeft - slides[0].offsetLeft;
  let now = 0;

  function fit() { row.style.height = `${slides[now].offsetHeight}px`; }
  function mark() {
    count.textContent = now + 1;
    buttons[0].setAttribute('aria-disabled', now === 0);
    buttons[1].setAttribute('aria-disabled', now === slides.length - 1);
  }

  row.addEventListener('scroll', () => {
    const next = Math.min(slides.length - 1, Math.max(0, Math.round(row.scrollLeft / step())));
    if (next === now) return;
    now = next;
    mark();
    fit();
    // Swiped from far down a long project: start the next one at its top, unless the keyboard focus moved into it
    if (row.getBoundingClientRect().top < 0 && !slides[now].contains(document.activeElement)) {
      pager.scrollIntoView({ behavior: still.matches ? 'auto' : 'smooth' });
    }
  }, { passive: true });

  let to = 0, asked = -Infinity;
  buttons.forEach(button => button.addEventListener('click', event => {
    const from = event.timeStamp - asked < 500 ? to : now;   // a second quick click counts from where the first is heading
    asked = event.timeStamp;
    to = Math.min(slides.length - 1, Math.max(0, from + +button.dataset.go));
    row.scrollTo({ left: to * step(), behavior: still.matches ? 'auto' : 'smooth' });
  }));

  // A reload does not slide the row back to the project named in the address
  const named = slides.findIndex(slide => slide.id === location.hash.slice(1));
  if (named > 0) { now = named; row.scrollLeft = slides[now].offsetLeft; }
  mark();
  fit();
  const watch = new ResizeObserver(fit);   // language, window width, late images
  slides.forEach(slide => watch.observe(slide));
})();
