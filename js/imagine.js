/* Imagined futures. Two modes share one viewer:
   "act": a precomputed rollout per start frame and action (decoded sheet 33 columns by 3 cameras, latent sheet 9 by 3);
   "rec": rollouts under the recorded actions (real and decoded sheets 17 by 3, latent sheet 5 by 6, top 3 rows predicted).
   Every pane stacks the latent map under the decoded frame; the slider wipes between them.
   The control of "act" is a small 3D model of the two arms (three.js) in the robot base frame (x forward, y left, z up). */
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

  /* ---- the two arms as a small 3D model: light grey surfaces, thin black edges and outlines ----
     Base frame (x forward, y left, z up) maps to three.js as (-y, z, -x); the camera stands behind the robot. */
  var T=window.THREE, R3=null;
  function V(x,y,z){ return new T.Vector3(-y,z,-x); }
  function build(){
    var box=svg.getBoundingClientRect(), W=Math.max(240,Math.round(box.width)), H=Math.round(W*0.86), rnd;
    try{ rnd=new T.WebGLRenderer({antialias:true,alpha:true}); }catch(e){ return null; }
    rnd.setPixelRatio(Math.min(2,window.devicePixelRatio||1)); rnd.setSize(W,H); svg.appendChild(rnd.domElement);
    var tip=document.createElement('span'); tip.className='im-tip'; tip.hidden=true; svg.appendChild(tip);
    var scene3=new T.Scene(), cam=new T.PerspectiveCamera(27,W/H,0.1,20);
    scene3.add(new T.HemisphereLight(0xffffff,0xb4b8bc,0.90)); var sun=new T.DirectionalLight(0xffffff,0.16); sun.position.set(1.5,3,2.5); scene3.add(sun);
    var GREY=new T.MeshLambertMaterial({color:0xeceef0,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});
    var TINT=new T.MeshLambertMaterial({color:0xc9dbe8,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});
    var DARK=new T.MeshLambertMaterial({color:0x8d9196,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});
    var EDGE=new T.LineBasicMaterial({color:0x111111});
    var HULL=new T.ShaderMaterial({side:T.BackSide,uniforms:{t:{value:0.0034}},
      vertexShader:'uniform float t;void main(){vec4 mv=modelViewMatrix*vec4(position,1.0);mv.xyz+=normalize(normalMatrix*normal)*t;gl_Position=projectionMatrix*mv;}',
      fragmentShader:'void main(){gl_FragColor=vec4(0.07,0.07,0.07,1.0);}'});
    function part(geo,mat,parent){ var m=new T.Mesh(geo,mat||GREY); m.add(new T.Mesh(geo,HULL)); m.add(new T.LineSegments(new T.EdgesGeometry(geo,28),EDGE)); (parent||scene3).add(m); return m; }
    function cyl(r0,r1,h,seg){ return new T.CylinderGeometry(r0,r1,h,seg||28); }
    var UP=new T.Vector3(0,1,0);
    function span(m,a,b){ var d=b.clone().sub(a), n=d.length(); m.position.copy(a).addScaledVector(d,0.5); m.quaternion.setFromUnitVectors(UP,d.multiplyScalar(1/n)); m.scale.set(1,n,1); }
    function aim(m,pos,dir){ m.position.copy(pos); m.quaternion.setFromUnitVectors(UP,dir.clone().normalize()); }
    /* body: chassis, lift column, chest, neck, head with the camera */
    var g=new T.GridHelper(2.4,12,0xc6c8cb,0xdcdee0); g.position.copy(V(0.25,0,0)); scene3.add(g);
    part(new T.BoxGeometry(0.46,0.20,0.52)).position.copy(V(-0.02,0,0.14));
    part(cyl(0.085,0.085,0.07)).position.copy(V(-0.02,0,0.275));
    part(new T.BoxGeometry(0.15,0.52,0.15)).position.copy(V(-0.02,0,0.57));
    part(new T.BoxGeometry(0.19,0.10,0.19)).position.copy(V(-0.02,0,0.86));
    part(new T.BoxGeometry(0.34,0.26,0.20)).position.copy(V(-0.01,0,1.03));
    part(cyl(0.045,0.05,0.06)).position.copy(V(0,0,1.19));
    var head=part(new T.BoxGeometry(0.17,0.11,0.14)); head.position.copy(V(0.02,0,1.275)); head.rotation.x=-0.22;
    var lens=part(cyl(0.028,0.028,0.03),DARK,head); lens.rotation.x=Math.PI/2; lens.position.set(0,0,-0.08);
    /* arms */
    var arms={}, picks=[], L1=0.33, L2=0.32;
    [['L',1],['R',-1]].forEach(function(a){ var id=a[0], side=a[1], A={side:side,sh:V(0.0,0.235*side,1.07),rest:V(0.46,0.34*side,0.92)};
      A.mats=[]; function pm(geo){ var m=part(geo,GREY); A.mats.push(m); return m; }
      var sj=pm(cyl(0.062,0.062,0.11)); sj.rotation.z=Math.PI/2; sj.position.copy(V(0.0,0.20*side,1.07));
      A.upper=pm(cyl(0.036,0.040,1)); A.elbow=pm(new T.SphereGeometry(0.046,24,16)); A.fore=pm(cyl(0.030,0.035,1));
      A.rings=[pm(cyl(0.046,0.046,0.035)),pm(cyl(0.044,0.044,0.03)),pm(cyl(0.040,0.040,0.03)),pm(cyl(0.038,0.038,0.035))];
      A.wrist=pm(cyl(0.040,0.040,0.045)); A.palm=pm(new T.BoxGeometry(0.105,0.05,0.055));
      A.f1=pm(new T.BoxGeometry(0.016,0.105,0.032)); A.f2=pm(new T.BoxGeometry(0.016,0.105,0.032));
      A.trail=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3()]),new T.LineDashedMaterial({color:0x1e567e,dashSize:0.018,gapSize:0.014})); scene3.add(A.trail);
      A.dot=new T.Mesh(new T.SphereGeometry(0.012,12,8),new T.MeshBasicMaterial({color:0x1e567e})); scene3.add(A.dot);
      A.arrows={}; A.grp=new T.Group(); scene3.add(A.grp);
      Object.keys(DIRS).forEach(function(k){ var d=DIRS[k], dv=V(d[0],d[1],d[2]), mat=new T.MeshBasicMaterial({color:0x111111});
        var sh=new T.Mesh(cyl(0.0075,0.0075,0.13,12),mat), hd=new T.Mesh(new T.ConeGeometry(0.024,0.062,20),mat), hit=new T.Mesh(cyl(0.045,0.045,0.22,8),new T.MeshBasicMaterial({visible:false}));
        aim(sh,dv.clone().multiplyScalar(0.135),dv); aim(hd,dv.clone().multiplyScalar(0.225),dv); aim(hit,dv.clone().multiplyScalar(0.17),dv);
        hit.userData={arm:id,dir:k}; A.grp.add(sh); A.grp.add(hd); A.grp.add(hit); picks.push(hit); A.arrows[k]={mat:mat,tip:dv.clone().multiplyScalar(0.33)}; });
      arms[id]=A; });
    function pose(A,h){ var sh=A.sh, d=h.clone().sub(sh), n=Math.min(d.length(),L1+L2-0.004), u=d.clone().normalize(), hh=sh.clone().addScaledVector(u,n);
      var a=(L1*L1-L2*L2+n*n)/(2*n), ht=Math.sqrt(Math.max(L1*L1-a*a,0.0001)), w=V(-0.25,A.side*1.0,-0.45); w.addScaledVector(u,-w.dot(u)).normalize();
      var e=sh.clone().addScaledVector(u,a).addScaledVector(w,ht), f=hh.clone().sub(e).normalize();
      span(A.upper,sh,e); A.elbow.position.copy(e); span(A.fore,e,hh);
      var u1=e.clone().sub(sh).normalize(); aim(A.rings[0],sh.clone().addScaledVector(u1,0.07),u1); aim(A.rings[1],sh.clone().addScaledVector(u1,L1-0.075),u1); aim(A.rings[2],e.clone().addScaledVector(f,0.075),f); aim(A.rings[3],e.clone().addScaledVector(f,L2-0.055),f);
      aim(A.wrist,hh.clone().addScaledVector(f,0.02),f);
      var q=new T.Quaternion().setFromUnitVectors(UP,f), lat=new T.Vector3(1,0,0).applyQuaternion(q), c=hh.clone().addScaledVector(f,0.065);
      A.palm.position.copy(c); A.palm.quaternion.copy(q);
      A.f1.quaternion.copy(q); A.f2.quaternion.copy(q); A.f1.position.copy(c).addScaledVector(f,0.075).addScaledVector(lat,0.040); A.f2.position.copy(c).addScaledVector(f,0.075).addScaledVector(lat,-0.040);
      return c.addScaledVector(f,0.085); }
    var az=0.42, elv=0.88, hover=null, target=V(0.34,0,0.93);
    function frame(prog){
      ['L','R'].forEach(function(id){ var A=arms[id], mv=(dir!=='hold'&&arm===id), h=A.rest.clone();
        var c0=pose(A,A.rest).clone(); if(mv){ var d=DIRS[dir]; h.add(V(d[0],d[1],d[2]).multiplyScalar(0.13*prog)); }
        var c=pose(A,h); A.grp.position.copy(c);
        A.mats.forEach(function(m){ m.material=mv?TINT:GREY; });
        A.trail.visible=A.dot.visible=mv&&prog>0.02; A.trail.geometry.setFromPoints([c0,c]); A.trail.computeLineDistances(); A.dot.position.copy(c0);
        Object.keys(A.arrows).forEach(function(k){ var on=(mv&&dir===k), hv=(hover&&hover.arm===id&&hover.dir===k); A.arrows[k].mat.color.set(on||hv?0x1e567e:0x111111); }); });
      var D=2.25; cam.position.set(target.x+D*Math.cos(elv)*Math.sin(az),target.y+D*Math.sin(elv),target.z+D*Math.cos(elv)*Math.cos(az)); cam.lookAt(target);
      rnd.render(scene3,cam);
      var lab=hover;
      if(lab){ var A2=arms[lab.arm], p=A2.arrows[lab.dir].tip.clone().add(A2.grp.position).project(cam);
        tip.textContent=DIRS[lab.dir][3]; tip.style.left=((p.x+1)/2*W)+'px'; tip.style.top=((1-p.y)/2*H)+'px'; tip.hidden=false; } else tip.hidden=true;
    }
    /* pointer: click an arrow, drag to turn the view */
    var ray=new T.Raycaster(), el3=rnd.domElement, down=null, prog0=0;
    function hitAt(e){ var r=el3.getBoundingClientRect(); ray.setFromCamera(new T.Vector2((e.clientX-r.left)/r.width*2-1,-((e.clientY-r.top)/r.height*2-1)),cam);
      scene3.updateMatrixWorld(); var h=ray.intersectObjects(picks,false); return h.length?h[0].object.userData:null; }
    el3.addEventListener('pointerdown',function(e){ down={x:e.clientX,y:e.clientY,az:az,el:elv,moved:false}; el3.setPointerCapture(e.pointerId); });
    el3.addEventListener('pointermove',function(e){
      if(down){ var dx=e.clientX-down.x, dy=e.clientY-down.y; if(Math.abs(dx)+Math.abs(dy)>5) down.moved=true;
        if(down.moved){ az=Math.max(-1.2,Math.min(1.2,down.az-dx*0.008)); elv=Math.max(0.12,Math.min(1.25,down.el+dy*0.008)); frame(R3.prog); } return; }
      var h=hitAt(e), ch=(h?h.arm+h.dir:'')!==(hover?hover.arm+hover.dir:''); hover=h; el3.style.cursor=h?'pointer':'grab'; if(ch) frame(R3.prog); });
    el3.addEventListener('pointerup',function(e){ var d=down; down=null; if(d&&!d.moved){ var h=hitAt(e); if(h){ arm=h.arm; dir=h.dir; load(); } } });
    el3.addEventListener('pointerleave',function(){ if(hover){ hover=null; frame(R3.prog); } });
    return {prog:0,frame:frame};
  }
  function robot(prog){
    if(R3===null){ R3=T?build():false;
      if(!R3){ svg.classList.add('flat'); ['L','R'].forEach(function(id){ Object.keys(DIRS).forEach(function(k){
        svg.appendChild(mk('button',(id==='L'?'Left ':'Right ')+DIRS[k][3],function(){ arm=id; dir=k; load(); })); }); }); } }
    if(R3){ R3.prog=prog; R3.frame(prog); }
  }
  wipe(); load();
})();
