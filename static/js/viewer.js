(function () {
  const viewer = document.querySelector('.viewer');
  if (!viewer || !viewer.showModal) return;
  const preview = viewer.querySelector('img');
  document.querySelectorAll('.prose img').forEach(img => {
    if (img.closest('a, button')) return;
    const link = document.createElement('a');
    link.href = img.src;
    link.dataset.zoom = '';
    img.replaceWith(link);
    link.append(img);
  });
  document.addEventListener('click', event => {
    const link = event.target.closest('a[data-zoom]');
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    preview.src = link.href;
    preview.alt = link.querySelector('img').alt;
    viewer.showModal();
  });
  viewer.addEventListener('click', () => viewer.close());
})();
