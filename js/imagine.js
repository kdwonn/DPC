/* Imagined futures. Two modes share one viewer:
   "act": a precomputed rollout per start frame and action (decoded sheet 33 columns by 3 cameras, latent sheet 9 by 3);
   "rec": rollouts under the recorded actions (real and decoded sheets 17 by 3, latent sheet 5 by 6, top 3 rows predicted).
   Every pane stacks the latent map under the decoded frame; the slider wipes between them.
   The control of "act" is a schematic of the two arms in the robot base frame (x forward, y left, z up). */
(function(){
  var root=document.querySelector('[data-im]'); if(!root) return;
  var base='assets/imagine/';
  var REC=[['oatmeal','Prepare oatmeal porridge'],['drawer','Open the drawer and store items'],['toys','Store toys'],
    ['pot','Wash the pot and spatula'],['sandwich','Make sandwiches with salad dressing'],['microwave','Heat the food in the microwave'],
    ['drawer2','Open the drawer and store items'],['basket','Restock the hanging basket area']];
  var SCENES=[['drawer','Drawer'],['oatmeal','Oatmeal'],['sandwich','Sandwich'],['microwave','Microwave']];
  var DIRS={fwd:[1,0,0,'forward'],back:[-1,0,0,'back'],left:[0,1,0,'left'],right:[0,-1,0,'right'],up:[0,0,1,'up'],down:[0,0,-1,'down']};
  var q=function(s){ return root.querySelector(s); }, qa=function(s){ return [].slice.call(root.querySelectorAll(s)); };
  var panes=qa('.im-pane'), realRow=qa('[data-row=real]'), title=q('[data-im-title]'), count=q('[data-im-count]');
  var play=q('[data-im-play]'), time=q('[data-im-time]'), mix=q('[data-im-mix]'), svg=q('[data-im-robot]');
  var modes=qa('[data-mode]'), sideAct=q('[data-side=act]'), sideRec=q('[data-side=rec]');
  var sceneBox=q('[data-im-scenes]'), clipBox=q('[data-im-clips]'), hold=q('[data-im-hold]');
  var mode='act', scene=0, clip=0, arm='R', dir='left', f=0, N=33, cur=null, timer=null, ticks=[], cache={};
  var still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;

  function mk(tag,txt,fn){ var b=document.createElement(tag); b.type='button'; b.innerHTML=txt; b.addEventListener('click',fn); return b; }
  SCENES.forEach(function(s,i){ sceneBox.appendChild(mk('button',s[1],function(){ scene=i; load(); })); });
  REC.forEach(function(c,i){ clipBox.appendChild(mk('button','<span>'+('0'+(i+1)).slice(-2)+'</span>'+c[1],function(){ clip=i; load(); })); });
  modes.forEach(function(b){ b.addEventListener('click',function(){ mode=b.dataset.mode; load(); }); });
  hold.addEventListener('click',function(){ dir='hold'; load(); });

  function spec(){
    if(mode==='rec'){ var id=REC[clip][0];
      return {key:'rec'+id,dec:base+id+'_dec.jpg',lat:base+id+'_pca.png',real:base+id+'_real.jpg',N:17,lc:5,lr:6,title:REC[clip][1]}; }
    var k=SCENES[scene][0]+'_'+(dir==='hold'?'hold':arm+'_'+dir);
    return {key:k,dec:base+'cf/'+k+'.webp',lat:base+'cf/'+k+'_pca.png',real:null,N:33,lc:9,lr:3,
      title:dir==='hold'?'Your action: both arms hold still':'Your action: '+(arm==='L'?'left':'right')+' arm moves '+DIRS[dir][3]};
  }
  function pre(u,cb){ if(!u||cache[u]) return cb(); var im=new Image(); im.onload=function(){ cache[u]=1; cb(); }; im.src=u; }
  function press(list,on){ list.forEach(function(b,i){ b.setAttribute('aria-pressed',on(b,i)?'true':'false'); }); }
  function load(){
    var s=spec();
    press(modes,function(b){ return b.dataset.mode===mode; });
    press([].slice.call(sceneBox.children),function(b,i){ return i===scene; });
    press([].slice.call(clipBox.children),function(b,i){ return i===clip; });
    hold.setAttribute('aria-pressed',dir==='hold'?'true':'false');
    sideAct.hidden=mode!=='act'; sideRec.hidden=mode!=='rec';
    realRow.forEach(function(e){ e.hidden=mode!=='rec'; });
    title.textContent=s.title;
    pre(s.dec,function(){ pre(s.lat,function(){ pre(s.real,function(){
      if(s.key!==spec().key) return;
      cur=s; N=s.N; ticksFor(N);
      panes.forEach(function(p){
        if(p.dataset.kind==='real'){ p.style.backgroundImage=s.real?'url('+s.real+')':'none'; p.style.backgroundSize=(N*100)+'% 300%'; return; }
        p.children[0].style.backgroundImage='url('+s.lat+')'; p.children[0].style.backgroundSize=(s.lc*100)+'% '+(s.lr*100)+'%';
        p.children[1].style.backgroundImage='url('+s.dec+')'; p.children[1].style.backgroundSize=(N*100)+'% 300%';
      });
      f=0; draw(); if(!still) start();
    }); }); });
  }
  function ticksFor(n){ if(ticks.length===n) return; time.innerHTML=''; ticks=[];
    for(var i=0;i<n;i++){ var t=document.createElement('i'); if(i===0) t.className='obs'; time.appendChild(t); ticks.push(t); } }
  function wipe(){ var v=+mix.value; panes.forEach(function(p){ if(p.dataset.kind==='real') return;
    p.children[1].style.clipPath='inset(0 0 0 '+(100-v)+'%)'; p.children[2].style.left=(100-v)+'%'; p.children[2].hidden=(v<=0||v>=100); }); }
  function draw(){
    if(!cur) return; var lat=Math.ceil(f/4), x=(f/(N-1)*100)+'% ';
    panes.forEach(function(p){ var cam=+p.dataset.cam;
      if(p.dataset.kind==='real'){ p.style.backgroundPosition=x+(cam/2*100)+'%'; return; }
      p.children[0].style.backgroundPosition=(lat/(cur.lc-1)*100)+'% '+(cam/(cur.lr-1)*100)+'%';
      p.children[1].style.backgroundPosition=x+(cam/2*100)+'%';
    });
    ticks.forEach(function(t,j){ t.classList.toggle('on',j===f); });
    count.textContent=f===0?'observed frame':'imagined +'+(f*4/30).toFixed(2)+' s';
    if(mode==='act') robot(f/(N-1));
  }
  function stop(){ if(timer){ clearInterval(timer); timer=null; } play.textContent='Play'; }
  function start(){ stop(); timer=setInterval(function(){ f=(f+1)%N; draw(); },213); play.textContent='Pause'; }
  play.addEventListener('click',function(){ timer?stop():start(); });
  function seek(e){ var r=time.getBoundingClientRect(); f=Math.min(N-1,Math.max(0,Math.floor((e.clientX-r.left)/r.width*N))); stop(); draw(); }
  time.addEventListener('click',seek);
  time.addEventListener('mousemove',function(e){ if(e.buttons===1) seek(e); });
  mix.addEventListener('input',wipe);

  /* ---- the two arms, drawn in an isometric view from behind the robot ---- */
  var NS='http://www.w3.org/2000/svg', S=205, CX=140, CY=196, Z0=0.74;
  /* oblique view from above and behind, like the head camera: forward is up, left is left, height leans up and right */
  function P(v){ var z=v[2]-Z0; return [CX+S*(-v[1]+0.50*z), CY-S*(v[0]+0.36*z)]; }
  function add(a,b,k){ return [a[0]+b[0]*k,a[1]+b[1]*k,a[2]+b[2]*k]; }
  function el(tag,at,parent){ var e=document.createElementNS(NS,tag); for(var k in at) e.setAttribute(k,at[k]); (parent||svg).appendChild(e); return e; }
  function line(a,b,at,parent){ var p=P(a), r=P(b); at.x1=p[0]; at.y1=p[1]; at.x2=r[0]; at.y2=r[1]; return el('line',at,parent); }
  function poly(pts,at,parent){ at.points=pts.map(function(v){ return P(v).join(','); }).join(' '); return el('polygon',at,parent); }
  function elbow(sh,h,side){ var L=0.30, d=[h[0]-sh[0],h[1]-sh[1],h[2]-sh[2]], n=Math.sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
    var m=add(sh,d,0.5), u=[d[0]/n,d[1]/n,d[2]/n], w=[-0.3,side,-0.3], k=w[0]*u[0]+w[1]*u[1]+w[2]*u[2];
    w=[w[0]-k*u[0],w[1]-k*u[1],w[2]-k*u[2]]; var wn=Math.sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2])||1, hh=Math.sqrt(Math.max(L*L-n*n/4,0.0004));
    return add(m,[w[0]/wn,w[1]/wn,w[2]/wn],hh); }
  function arrowHead(tip,d){ var t=P(tip), b=P(add(tip,d,-0.055)), dx=t[0]-b[0], dy=t[1]-b[1], n=Math.sqrt(dx*dx+dy*dy)||1, px=-dy/n*5.5, py=dx/n*5.5;
    return 'M'+t[0]+' '+t[1]+'L'+(b[0]+px)+' '+(b[1]+py)+'L'+(b[0]-px)+' '+(b[1]-py)+'Z'; }
  function robot(prog){
    svg.innerHTML='';
    function box(x0,x1,y0,y1,z0,z1,fills){
      poly([[x0,y0,z0],[x0,y1,z0],[x0,y1,z1],[x0,y0,z1]],{fill:fills[1]});
      poly([[x0,y1,z0],[x1,y1,z0],[x1,y1,z1],[x0,y1,z1]],{fill:fills[2]});
      poly([[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]],{fill:fills[0]}); }
    box(-0.10,0.08,-0.21,0.21,0.74,1.00,['#3a3a3a','#1c1c1c','#111']);
    box(-0.06,0.07,-0.075,0.075,1.00,1.16,['#4a4a4a','#262626','#161616']);
    [['L',1],['R',-1]].forEach(function(a){
      var id=a[0], side=a[1], sh=[0.0,0.23*side,0.96], rest=[0.42,0.30*side,0.74], mv=(dir!=='hold'&&arm===id);
      var h=mv?add(rest,DIRS[dir],0.15*prog):rest, col=mv?'var(--acc,#1e567e)':'#111';
      if(mv&&prog>0.02){ var e0=elbow(sh,rest,side);
        line(sh,e0,{stroke:'#9a9da1','stroke-width':9,'stroke-linecap':'round','stroke-dasharray':'1 13'});
        line(e0,rest,{stroke:'#9a9da1','stroke-width':9,'stroke-linecap':'round','stroke-dasharray':'1 13'}); }
      var e=elbow(sh,h,side);
      line(sh,e,{stroke:col,'stroke-width':13,'stroke-linecap':'round'}); line(e,h,{stroke:col,'stroke-width':11,'stroke-linecap':'round'});
      line(add(h,[0,0.035,0],1),add(h,[0.085,0.035,0],1),{stroke:col,'stroke-width':5,'stroke-linecap':'round'});
      line(add(h,[0,-0.035,0],1),add(h,[0.085,-0.035,0],1),{stroke:col,'stroke-width':5,'stroke-linecap':'round'});
      var hp=P(h); el('circle',{cx:hp[0],cy:hp[1],r:7.5,fill:'#fff',stroke:col,'stroke-width':3});
      Object.keys(DIRS).forEach(function(k){ var d=DIRS[k], a0=add(h,d,0.07), a1=add(h,d,0.21), on=(mv&&dir===k);
        var g=el('g',{'class':'arw'+(on?' on':''),tabindex:0,role:'button','aria-label':(id==='L'?'Left':'Right')+' arm '+d[3]});
        line(a0,a1,{stroke:'transparent','stroke-width':24,'stroke-linecap':'round'},g);
        line(a0,add(a1,d,-0.04),{'class':'v','stroke-width':on?4.5:3,'stroke-linecap':'round'},g);
        el('path',{d:arrowHead(a1,d),'stroke-width':1.5,'stroke-linejoin':'round'},g);
        var tp=P(add(h,d,0.275)), tx=el('text',{x:tp[0],y:tp[1]+3,'text-anchor':'middle'},g); tx.textContent=d[3];
        function go(){ arm=id; dir=k; load(); }
        g.addEventListener('click',go); g.addEventListener('keydown',function(ev){ if(ev.key==='Enter'||ev.key===' '){ ev.preventDefault(); go(); } });
      });
      var lp=P([-0.02,0.40*side,0.74]), lt=el('text',{'class':'lb',x:lp[0],y:lp[1],'text-anchor':'middle'}); lt.textContent=id==='L'?'left arm':'right arm';
    });
  }
  wipe(); load();
})();
