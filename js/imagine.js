/* Rollout viewer of the "Imagined futures" section.
   One sprite sheet per clip and row kind: real and decoded frames are 17 columns by 3 cameras,
   the latent map is 5 columns (one per latent) by 3 cameras. */
(function(){
  var root=document.querySelector('[data-im]'); if(!root) return;
  var CLIPS=[['oatmeal','Prepare oatmeal porridge'],['drawer','Open the drawer and store items'],['toys','Store toys'],
    ['pot','Wash the pot and spatula'],['sandwich','Make sandwiches with salad dressing'],['microwave','Heat the food in the microwave'],
    ['drawer2','Open the drawer and store items'],['basket','Restock the hanging basket area']];
  var N=17, G=4, FPS=7.5, base='assets/imagine/';
  var tabs=root.querySelector('[data-im-tabs]'), panes=[].slice.call(root.querySelectorAll('.im-pane'));
  var title=root.querySelector('[data-im-title]'), count=root.querySelector('[data-im-count]');
  var play=root.querySelector('[data-im-play]'), time=root.querySelector('[data-im-time]');
  var clip=0, f=0, timer=null, ticks=[];
  for(var i=0;i<N;i++){ var t=document.createElement('i'); if(i===0) t.className='obs'; time.appendChild(t); ticks.push(t); }
  CLIPS.forEach(function(c,i){
    var b=document.createElement('button'); b.type='button'; b.textContent=('0'+(i+1)).slice(-2); b.title=c[1];
    b.setAttribute('aria-label',c[1]); b.setAttribute('aria-pressed',i===0?'true':'false');
    b.addEventListener('click',function(){ select(i); }); tabs.appendChild(b);
  });
  function select(i){
    clip=i; f=0; [].forEach.call(tabs.children,function(b,j){ b.setAttribute('aria-pressed',j===i?'true':'false'); });
    var id=CLIPS[i][0]; title.textContent=CLIPS[i][1];
    panes.forEach(function(p){ var k=p.dataset.kind; p.style.backgroundImage='url('+base+id+'_'+(k==='lat'?'pca.png':k+'.jpg')+')'; });
    draw();
  }
  function draw(){
    var lat=Math.ceil(f/G);
    panes.forEach(function(p){
      var cam=+p.dataset.cam;
      if(p.dataset.kind==='lat') p.style.backgroundPosition=(lat/4*100)+'% '+(cam/5*100)+'%';
      else p.style.backgroundPosition=(f/(N-1)*100)+'% '+(cam/2*100)+'%';
    });
    ticks.forEach(function(t,j){ t.classList.toggle('on',j===f); });
    count.textContent=f===0?'observed frame':'+'+(f*4/30).toFixed(2)+' s  ·  latent '+lat+' of 4';
  }
  function stop(){ if(timer){ clearInterval(timer); timer=null; } play.textContent='Play'; }
  function start(){ stop(); timer=setInterval(function(){ f=(f+1)%N; draw(); },1000/FPS*1.6); play.textContent='Pause'; }
  play.addEventListener('click',function(){ timer?stop():start(); });
  function seek(e){ var r=time.getBoundingClientRect(); f=Math.min(N-1,Math.max(0,Math.floor((e.clientX-r.left)/r.width*N))); stop(); draw(); }
  time.addEventListener('click',seek);
  time.addEventListener('mousemove',function(e){ if(e.buttons===1) seek(e); });
  select(0);
  if(!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches)) start(); else stop();
})();

/* Action picker: one precomputed rollout per scene and action.
   Decoded sheet: 33 columns by 3 cameras. Latent sheet: 9 columns (one per latent) by 3 cameras. */
(function(){
  var root=document.querySelector('[data-cf]'); if(!root) return;
  var SCENES=[['drawer','Open the drawer and store items'],['oatmeal','Prepare oatmeal porridge'],
    ['sandwich','Make sandwiches with salad dressing'],['microwave','Heat the food in the microwave']];
  var NAMES={hold:'both arms hold still',fwd:'moves forward',back:'moves back',left:'moves left',right:'moves right',up:'moves up',down:'moves down'};
  var N=33, G=4, base='assets/imagine/cf/';
  var panes=[].slice.call(root.querySelectorAll('.im-pane')), scenes=root.querySelector('[data-cf-scenes]');
  var title=root.querySelector('[data-cf-title]'), count=root.querySelector('[data-cf-count]');
  var play=root.querySelector('[data-cf-play]'), time=root.querySelector('[data-cf-time]');
  var arms=[].slice.call(root.querySelectorAll('[data-arm]')), dirs=[].slice.call(root.querySelectorAll('[data-dir]'));
  var scene=0, arm='R', dir='hold', f=0, timer=null, ticks=[], cache={};
  var still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;
  for(var i=0;i<N;i++){ var t=document.createElement('i'); if(i===0) t.className='obs'; time.appendChild(t); ticks.push(t); }
  SCENES.forEach(function(s,i){
    var b=document.createElement('button'); b.type='button'; b.textContent=('0'+(i+1)).slice(-2)+'  '+s[1];
    b.setAttribute('aria-pressed',i===0?'true':'false'); b.addEventListener('click',function(){ scene=i; load(); }); scenes.appendChild(b);
  });
  function key(){ return SCENES[scene][0]+'_'+(dir==='hold'?'hold':arm+'_'+dir); }
  function pre(u,cb){ if(cache[u]) return cb(); var im=new Image(); im.onload=function(){ cache[u]=1; cb(); }; im.src=u; }
  function load(){
    var k=key(), dec=base+k+'.webp', lat=base+k+'_pca.png';
    [].forEach.call(scenes.children,function(b,j){ b.setAttribute('aria-pressed',j===scene?'true':'false'); });
    arms.forEach(function(b){ b.setAttribute('aria-pressed',b.dataset.arm===arm?'true':'false'); });
    dirs.forEach(function(b){ b.setAttribute('aria-pressed',b.dataset.dir===dir?'true':'false'); });
    title.textContent=dir==='hold'?'Action: '+NAMES.hold:'Action: '+(arm==='L'?'left':'right')+' arm '+NAMES[dir];
    pre(dec,function(){ pre(lat,function(){
      if(k!==key()) return;
      panes.forEach(function(p){ p.style.backgroundImage='url('+(p.dataset.kind==='lat'?lat:dec)+')'; });
      f=0; draw(); if(!still) start();
    }); });
  }
  function draw(){
    var l=Math.ceil(f/G);
    panes.forEach(function(p){
      var cam=+p.dataset.cam;
      if(p.dataset.kind==='lat') p.style.backgroundPosition=(l/8*100)+'% '+(cam/2*100)+'%';
      else p.style.backgroundPosition=(f/(N-1)*100)+'% '+(cam/2*100)+'%';
    });
    ticks.forEach(function(t,j){ t.classList.toggle('on',j===f); });
    count.textContent=f===0?'observed frame':'imagined +'+(f*4/30).toFixed(2)+' s';
  }
  function stop(){ if(timer){ clearInterval(timer); timer=null; } play.textContent='Play'; }
  function start(){ stop(); timer=setInterval(function(){ f=(f+1)%N; draw(); },213); play.textContent='Pause'; }
  play.addEventListener('click',function(){ timer?stop():start(); });
  arms.forEach(function(b){ b.addEventListener('click',function(){ arm=b.dataset.arm; if(dir==='hold') dir='left'; load(); }); });
  dirs.forEach(function(b){ b.addEventListener('click',function(){ dir=b.dataset.dir; load(); }); });
  function seek(e){ var r=time.getBoundingClientRect(); f=Math.min(N-1,Math.max(0,Math.floor((e.clientX-r.left)/r.width*N))); stop(); draw(); }
  time.addEventListener('click',seek);
  time.addEventListener('mousemove',function(e){ if(e.buttons===1) seek(e); });
  dir='left'; load();
})();
