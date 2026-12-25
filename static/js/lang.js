// Language buttons. Every translated string sits in the page as [data-lang]; CSS shows the one named by
// <html data-show>. The <head> script applies the saved choice before first paint; this handles clicks.
(function(d) {
  var HTML_LANG = { en: 'en', zh: 'zh-CN', ja: 'ja' };
  var buttons = document.querySelectorAll('[data-set-lang]');

  function show(lang) {
    d.dataset.show = lang;
    // Blog posts keep the language they are written in.
    if (!d.hasAttribute('data-fixed-lang')) d.lang = HTML_LANG[lang];
    buttons.forEach(function(b) {
      b.setAttribute('aria-pressed', b.dataset.setLang === lang);
    });
  }

  buttons.forEach(function(b) {
    b.addEventListener('click', function() {
      var lang = b.dataset.setLang;
      show(lang);
      try { localStorage.setItem('lang', lang); } catch (e) {}
      if (typeof window.trackAnalyticsEvent === 'function') {
        window.trackAnalyticsEvent('switch_language', { language: lang });
      }
    });
  });

  show(d.dataset.show);
})(document.documentElement);
