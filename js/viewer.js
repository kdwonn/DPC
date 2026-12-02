/* Opening rollout viewer. One video per task holds the five panes (three cameras, the latent of the wrist frame, the
   predicted latent), so they play in sync at the recorded 15 frames per second. Tabs pick the task; the strip scrubs. */
(function(){
  var v=document.querySelector('[data-viewer]'); if(!v) return;
  var vid=v.querySelector('[data-vw-video]'), tabs=[].slice.call(document.querySelectorAll('[data-task]'));
  var time=v.querySelector('[data-vw-time]'), mark=time.querySelector('i'), count=v.querySelector('[data-vw-count]');
  var play=v.querySelector('[data-vw-play]'), no=v.querySelector('[data-vw-no]'), title=v.querySelector('[data-vw-title]');
  var held=!!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches), drag=false;
  function strip(task){ time.style.backgroundImage='url(assets/img/sp_'+task+'_wrist.jpg)'; }
  function draw(){
    var d=vid.duration||0, t=vid.currentTime||0;
    mark.style.left=(d?t/d*100:0)+'%'; count.textContent=t.toFixed(1)+' / '+d.toFixed(1)+' s';
  }
  function sync(){
    if(held) vid.pause(); else { var p=vid.play(); if(p&&p.catch) p.catch(function(){}); }
    play.textContent=held?'Play':'Pause';
  }
  function seek(e){ var r=time.getBoundingClientRect(), d=vid.duration||0; if(d) vid.currentTime=Math.min(d-0.01,Math.max(0,(e.clientX-r.left)/r.width*d)); draw(); }
  tabs.forEach(function(t,i){ t.addEventListener('click',function(){
    tabs.forEach(function(o){ o.setAttribute('aria-pressed',o===t?'true':'false'); });
    no.textContent=('0'+(i+1)).slice(-2); title.textContent=t.dataset.title; strip(t.dataset.task);
    vid.poster='assets/viewer/'+t.dataset.task+'.jpg'; vid.src='assets/viewer/'+t.dataset.task+'.mp4'; sync(); draw(); }); });
  play.addEventListener('click',function(){ held=!held; sync(); });
  time.addEventListener('pointerdown',function(e){ drag=true; time.setPointerCapture(e.pointerId); seek(e); });
  time.addEventListener('pointermove',function(e){ if(drag) seek(e); });
  time.addEventListener('pointerup',function(){ drag=false; });
  ['timeupdate','loadedmetadata','seeked'].forEach(function(n){ vid.addEventListener(n,draw); });
  (function tick(){ if(!vid.paused) draw(); requestAnimationFrame(tick); })();
  strip('banana'); sync(); draw();
})();
