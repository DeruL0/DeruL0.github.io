// Shared by the profile page and the blog layout.
(function() {
  // Light obfuscation only: deters casual scraping, not real secrecy.
  var key = 23;
  var encodedId = [80, 58, 32, 46, 83, 39, 32, 65, 47, 36, 77, 34];
  var measurementId = encodedId.map(function(code) {
    return String.fromCharCode(code ^ key);
  }).join('');
  if (!measurementId || measurementId.indexOf('G-') !== 0) return;

  window.trackAnalyticsEvent = function() {};

  var script = document.createElement('script');
  script.async = true;
  script.src = 'https://www.googletagmanager.com/gtag/js?id=' + encodeURIComponent(measurementId);
  // After the page itself: where the script is slow or blocked, it must not hold up loading
  window.addEventListener('load', function() { document.head.appendChild(script); });

  window.dataLayer = window.dataLayer || [];
  var gtag = function() {
    window.dataLayer.push(arguments);
  };
  gtag('js', new Date());
  gtag('config', measurementId, { anonymize_ip: true });

  window.trackAnalyticsEvent = function(eventName, params) {
    gtag('event', eventName, params || {});
  };
})();
