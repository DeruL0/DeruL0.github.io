(function () {
  if (!navigator.clipboard) return;
  const labels = {
    en: ['Copy', 'Copied', 'Select and copy manually'],
    zh: ['复制', '已复制', '请手动复制'],
    ja: ['コピー', 'コピーしました', '手動でコピーしてください']
  };
  const strings = labels[document.documentElement.lang.split('-')[0]] || labels.en;
  document.querySelectorAll('.prose pre > code').forEach(code => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy-code';
    button.textContent = strings[0];
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = strings[1];
      } catch {
        button.textContent = strings[2];
      }
      setTimeout(() => { button.textContent = strings[0]; }, 1800);
    });
    code.before(button);
  });
})();
