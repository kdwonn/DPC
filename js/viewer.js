/* Opening rollout viewer. One video per task holds the five panes (three cameras, the latent of the wrist frame, the
   predicted latent), so they play in sync at the recorded 15 frames per second. Tabs pick the task; the strip scrubs. */
(function(){
  var v=document.querySelector('[data-viewer]'); if(!v) return;
  var vid=v.querySelector('[data-vw-video]'), tabs=[].slice.call(document.querySelectorAll('[data-task]'));
  var time=v.querySelector('[data-vw-time]'), mark=time.querySelector('i'), count=v.querySelector('[data-vw-count]');
  var play=v.querySelector('[data-vw-play]'), no=v.querySelector('[data-vw-no]'), title=v.querySelector('[data-vw-title]');
  var held=!!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches), drag=false;
  function strip(task){ time.style.backgroundImage='url(assets/viewer/'+task+'_strip.jpg)'; }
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
  /* Phones: the five panes do not fit in one row. A second copy of the clip, kept in step with the first, shows the two
     latent panes in a row of their own; CSS crops each copy to its panes. */
  var mq=window.matchMedia?matchMedia('(max-width: 560px)'):null, twin=null, caps=v.querySelector('.vw-caps'), caps2=null;
  function phone(){
    var on=!!(mq&&mq.matches);
    if(on&&!twin){
      var box=document.createElement('div'); box.className='vw-video2'; twin=document.createElement('video');
      twin.muted=true; twin.playsInline=true; twin.setAttribute('playsinline',''); twin.setAttribute('muted',''); twin.preload='auto'; twin.setAttribute('aria-hidden','true');
      box.appendChild(twin); caps.after(box);
      caps2=document.createElement('div'); caps2.className='vw-caps two'; box.after(caps2);
      var s=caps.querySelectorAll('span'); caps2.appendChild(s[3]); caps2.appendChild(s[4]);
    }
    if(!on&&twin){ var s2=caps2.querySelectorAll('span'); caps.appendChild(s2[0]); caps.appendChild(s2[1]); caps2.remove(); twin.parentNode.remove(); twin=null; caps2=null; }
  }
  var lastSeek=0;
  function follow(){
    if(!twin) return;
    if(twin.getAttribute('src')!==vid.getAttribute('src')){
      /* a new clip: load it in the twin and start both copies together from the first frame, so no seek is needed */
      twin.poster=vid.poster; twin.setAttribute('src',vid.getAttribute('src'));
      twin.addEventListener('loadeddata',function once(){ twin.removeEventListener('loadeddata',once); try{ vid.currentTime=0; twin.currentTime=0; }catch(e){} lastSeek=Date.now(); follow(); });
      return;
    }
    if(twin.readyState<2) return;
    var d=(vid.currentTime||0)-(twin.currentTime||0), now=Date.now();
    if(Math.abs(d)>0.35&&!twin.seeking&&!vid.seeking&&now-lastSeek>1500){ lastSeek=now; try{ twin.currentTime=vid.currentTime; }catch(e){} }
    if(vid.paused!==twin.paused){ if(vid.paused) twin.pause(); else { var p=twin.play(); if(p&&p.catch) p.catch(function(){}); } }
  }
  phone(); if(mq){ if(mq.addEventListener) mq.addEventListener('change',phone); else if(mq.addListener) mq.addListener(phone); }
  setInterval(follow,200); ['play','pause','loadeddata'].forEach(function(n){ vid.addEventListener(n,follow); });
  vid.addEventListener('seeked',function(){ lastSeek=0; follow(); });
  strip('banana'); sync(); draw();
})();
