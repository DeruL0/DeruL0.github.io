// Blocks marked data-reveal rise once as they scroll in. Only blocks still off screen are hidden first,
// so nothing already painted ever disappears, and everything stays visible if this script does not run.
(function () {
  if (!window.IntersectionObserver) return;
  const observer = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) { target.classList.add('is-waiting'); continue; }
      target.classList.replace('is-waiting', 'is-in');
      observer.unobserve(target);
    }
  });
  document.querySelectorAll('[data-reveal]').forEach(el => observer.observe(el));
})();

// Home: dragging moves the line between the two halves of a picture.
document.querySelectorAll('.sweep__stage > input').forEach(input => {
  input.addEventListener('input', () => {
    input.parentElement.style.animation = 'none';
    input.parentElement.style.setProperty('--at', input.value);
  });
});
