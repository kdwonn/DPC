(function(){
  var v=document.querySelector('[data-viewer]'); if(!v) return;
  var panes=[].slice.call(v.querySelectorAll('.vw-pane')), tabs=[].slice.call(document.querySelectorAll('[data-task]'));
  var time=v.querySelector('[data-vw-time]'), mark=time.querySelector('i'), count=v.querySelector('[data-vw-count]');
  var play=v.querySelector('[data-vw-play]'), no=v.querySelector('[data-vw-no]'), title=v.querySelector('[data-vw-title]');
  var N=11, task='banana', f=0, timer=null;
  /* sprite strips: 11 frames side by side, one file per task and view */
  function sprite(task,kind){ return 'url(assets/img/sp_'+task+'_'+kind+'.jpg)'; }
  function draw(){
    panes.forEach(function(p){ p.style.backgroundImage=sprite(task,p.dataset.kind); p.style.backgroundPosition=(f/(N-1)*100)+'% 0'; });
    time.style.backgroundImage=sprite(task,'wrist'); mark.style.left=(f/N*100)+'%'; count.textContent=(f+1)+' / '+N;
  }
  function stop(){ if(timer){clearInterval(timer);timer=null;} play.textContent='Play'; }
  function start(){ stop(); timer=setInterval(function(){ f=(f+1)%N; draw(); },650); play.textContent='Pause'; }
  tabs.forEach(function(t,i){ t.addEventListener('click',function(){
    task=t.dataset.task; f=0; tabs.forEach(function(o){o.setAttribute('aria-pressed',o===t?'true':'false');});
    no.textContent=('0'+(i+1)).slice(-2); title.textContent=t.dataset.title; draw(); }); });
  play.addEventListener('click',function(){ timer?stop():start(); });
  time.addEventListener('click',function(e){ var r=time.getBoundingClientRect(); f=Math.min(N-1,Math.max(0,Math.floor((e.clientX-r.left)/r.width*N))); stop(); draw(); });
  draw();
  if(!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches)) start(); else stop();
})();
