// Rollout clips in the benchmark banners. Clips play only while on screen; a click pauses or plays.
// The manipulation banner holds one clip per benchmark and advances to the next when a clip ends.
(function () {
  var still = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var clips = [].slice.call(document.querySelectorAll('.bn .clip'));
  clips.forEach(function (box) {
    var v = box.querySelector('video'), tag = box.querySelector('.spd');
    var picks = [].slice.call(box.parentNode.querySelectorAll('.pick button'));
    var held = still, seen = false;
    function sync() {
      if (seen && !held) { var p = v.play(); if (p && p.catch) p.catch(function () {}); } else v.pause();
      box.classList.toggle('paused', held);
    }
    function show(i) {
      var b = picks[i];
      picks.forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
      v.poster = 'assets/rollouts/' + b.dataset.clip + '.jpg';
      v.src = 'assets/rollouts/' + b.dataset.clip + '.mp4';
      if (tag) tag.textContent = b.dataset.speed + '× speed';
      sync();
    }
    if (picks.length) {
      v.loop = false;
      v.addEventListener('ended', function () {
        var i = picks.findIndex(function (x) { return x.getAttribute('aria-pressed') === 'true'; });
        show((i + 1) % picks.length);
      });
      picks.forEach(function (b, i) { b.addEventListener('click', function () { show(i); }); });
    }
    box.addEventListener('click', function () { held = !held; sync(); });
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { seen = es[0].isIntersecting; sync(); }, { threshold: 0.25 }).observe(box);
    } else { seen = true; sync(); }
  });
})();
