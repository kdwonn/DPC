/* Table of contents in the right margin: marks the section that is being read. */
(function(){
  var links=[].slice.call(document.querySelectorAll('.toc a')); if(!links.length) return;
  var secs=links.map(function(a){ return document.getElementById(a.getAttribute('href').slice(1)); });
  function mark(){
    var y=window.innerHeight*0.35, on=0;
    secs.forEach(function(s,i){ if(s&&s.getBoundingClientRect().top<=y) on=i; });
    if(window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-2) on=links.length-1;
    links.forEach(function(a,i){ a.classList.toggle('on',i===on); if(i===on) a.setAttribute('aria-current','true'); else a.removeAttribute('aria-current'); });
  }
  var t=false;
  window.addEventListener('scroll',function(){ if(t) return; t=true; requestAnimationFrame(function(){ t=false; mark(); }); },{passive:true});
  window.addEventListener('resize',mark); mark();
  /* placeholder links do nothing until the real addresses are set */
  [].forEach.call(document.querySelectorAll('[data-soon]'),function(a){ a.addEventListener('click',function(e){ e.preventDefault(); }); });
})();
