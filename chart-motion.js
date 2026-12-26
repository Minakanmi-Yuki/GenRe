// Only play an entrance on first view or when the data series changes.
'use strict';
const revealChart = (() => {
  if (!('IntersectionObserver' in window)) return () => {};
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const keys = new WeakMap();
  const timers = new Map();
  function cancel(chart) {
    clearTimeout(timers.get(chart));
    timers.delete(chart);
  }
  function play(chart) {
    cancel(chart);
    observer.unobserve(chart);
    chart.classList.replace('chart-wait', 'chart-intro');
  }
  const observer = new IntersectionObserver(entries => {
    for (const {target, isIntersecting, intersectionRatio} of entries) {
      // Wait until the bottom-up bars are in view. Skip brief pass-throughs
      // when an anchor link scrolls the reader to a later section.
      const vertical = target.id === 'teaser-ap';
      if (!isIntersecting || intersectionRatio < (vertical ? .55 : .22)) {
        cancel(target);
      } else if (!timers.has(target)) {
        timers.set(target, setTimeout(() => play(target), vertical ? 140 : 65));
      }
    }
  }, {threshold: [.22, .55]});

  // A keyboard user can reach a bar before scrolling the whole plot into view.
  document.addEventListener('focusin', event => {
    const chart = event.target.closest('.chart-wait');
    if (chart) play(chart);
  });

  reduce.addEventListener('change', () => {
    if (!reduce.matches) return;
    observer.disconnect();
    timers.forEach((_, chart) => cancel(chart));
    document.querySelectorAll('.chart-intro, .chart-wait').forEach(chart =>
      chart.classList.remove('chart-intro', 'chart-wait'));
  });

  return (chart, key) => {
    const changed = keys.get(chart) !== key;
    keys.set(chart, key);
    if (!changed && chart.classList.contains('chart-wait')) return;
    cancel(chart);
    observer.unobserve(chart);
    chart.classList.remove('chart-intro', 'chart-wait');
    if (!changed || key == null || reduce.matches) return;
    chart.classList.add('chart-wait');
    observer.observe(chart);
  };
})();
