/* Charts start from zero and grow to their values when they scroll into view. Without this script, or when the reader
   prefers reduced motion, they show their final state. Printed numbers count up with the bars. */
(function(){
  if(!('IntersectionObserver' in window)) return;
  if(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  var charts=[].slice.call(document.querySelectorAll('[data-anim],.bars'));
  function count(el,ms,delay){
    var end=parseFloat(el.dataset.n), d=parseInt(el.dataset.d||'0',10), t0=null; el.textContent=(0).toFixed(d);
    setTimeout(function(){ requestAnimationFrame(function step(t){ if(t0===null) t0=t; var u=Math.min(1,(t-t0)/ms); u=1-Math.pow(1-u,3);
      el.textContent=(end*u).toFixed(d); if(u<1) requestAnimationFrame(step); else el.textContent=end.toFixed(d); }); },delay);
  }
  function play(c){
    void c.offsetWidth; c.classList.remove('pre');
    [].forEach.call(c.querySelectorAll('[data-n]'),function(el,i){ count(el,900,i*20); });
  }
  var io=new IntersectionObserver(function(es){ es.forEach(function(e){ if(e.isIntersecting){ io.unobserve(e.target); play(e.target); } }); },{threshold:.35});
  charts.forEach(function(c){ c.classList.add('pre'); io.observe(c); });
})();
