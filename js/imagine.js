/* Imagined futures. Two modes share one viewer:
   "act": a precomputed rollout per start frame and action (decoded sheet 33 columns by 3 cameras, latent sheet 9 by 3);
   "rec": rollouts under the recorded actions (real and decoded sheets 17 by 3, latent sheet 5 by 6, top 3 rows predicted).
   Every pane stacks the latent map under the decoded frame; the slider wipes between them.
   The control of "act" is a 3D model of two AgileX PiPER arms (three.js) in the robot base frame (x forward, y left, z up). */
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
  var modes=qa('[data-mode]'), sideAct=qa('[data-side=act]'), sideRec=qa('[data-side=rec]');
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
    sideAct.forEach(function(e){ e.hidden=mode!=='act'; }); sideRec.forEach(function(e){ e.hidden=mode!=='rec'; });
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

  /* ---- the control: two AgileX PiPER arms as a 3D model, light grey surfaces with thin black edges and outlines ----
     Everything lives in the robot base frame (x forward, y left, z up) under one root that maps it to three.js axes;
     the camera stands behind and above. The gripper follows the commanded direction by a small numeric IK. */
  var T=window.THREE, R3=null;
  function b64(str,Arr){ var bin=atob(str), u=new Uint8Array(bin.length); for(var i=0;i<bin.length;i++) u[i]=bin.charCodeAt(i); return new Arr(u.buffer); }
  function build(){
    if(!window.PIPER) return null;
    var box=svg.getBoundingClientRect(), W=Math.max(240,Math.round(box.width)), H=Math.round(W*0.80), rnd;
    try{ rnd=new T.WebGLRenderer({antialias:true,alpha:true}); }catch(e){ return null; }
    rnd.setPixelRatio(Math.min(2,window.devicePixelRatio||1)); rnd.setSize(W,H); svg.appendChild(rnd.domElement);
    var tip=document.createElement('span'); tip.className='im-tip'; tip.hidden=true; svg.appendChild(tip);
    var scene3=new T.Scene(), cam=new T.PerspectiveCamera(27,W/H,0.05,20), root=new T.Group();
    root.matrixAutoUpdate=false; root.matrix.makeBasis(new T.Vector3(0,0,-1),new T.Vector3(-1,0,0),new T.Vector3(0,1,0)); scene3.add(root);
    scene3.add(new T.HemisphereLight(0xffffff,0xb4b8bc,0.88)); var sun=new T.DirectionalLight(0xffffff,0.20); sun.position.set(1.5,3,2.5); scene3.add(sun);
    function surf(c){ return new T.MeshPhongMaterial({color:c,flatShading:true,shininess:0,specular:0x000000,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}); }
    var GREY=surf(0xeceef0), TINT=surf(0xc9dbe8), EDGE=new T.LineBasicMaterial({color:0x111111});
    var HULL=new T.ShaderMaterial({side:T.BackSide,uniforms:{t:{value:0.0014}},
      vertexShader:'uniform float t;void main(){vec4 mv=modelViewMatrix*vec4(position,1.0);mv.xyz+=normalize(normalMatrix*normal)*t;gl_Position=projectionMatrix*mv;}',
      fragmentShader:'void main(){gl_FragColor=vec4(0.07,0.07,0.07,1.0);}'});
    function part(geo,parent,list){ var m=new T.Mesh(geo,GREY); m.add(new T.Mesh(geo,HULL)); m.add(new T.LineSegments(new T.EdgesGeometry(geo,42),EDGE)); parent.add(m); if(list) list.push(m); return m; }
    function Q(q){ return new T.Quaternion(q[1],q[2],q[3],q[0]); }
    var GEO={}; PIPER.links.forEach(function(l){ var q=b64(l.v,Int16Array), n=q.length/3, pos=new Float32Array(q.length);
      for(var i=0;i<n;i++) for(var k=0;k<3;k++) pos[i*3+k]=l.lo[k]+(q[i*3+k]+32768)/65535*(l.hi[k]-l.lo[k]);
      var g=new T.BufferGeometry(); g.setAttribute('position',new T.BufferAttribute(pos,3)); g.setIndex(new T.BufferAttribute(b64(l.i,Uint16Array),1)); g.computeVertexNormals(); GEO[l.name]=g; });
    /* bench and ground */
    var grid=new T.GridHelper(2.4,12,0xc6c8cb,0xdcdee0); grid.rotation.x=Math.PI/2; grid.position.set(0.3,0,-0.045); root.add(grid);
    part(new T.BoxGeometry(0.26,0.86,0.04),root).position.set(-0.01,0,-0.02);
    var arms={}, picks=[], REST=[0,1.25,-0.95,0,0.55,0], IDX=[0,1,2,4];
    function fk(A,q){ for(var i=0;i<6;i++) A.j[i].rotation.z=q[i]; A.mount.updateMatrixWorld(true);
      var p=A.tool.getWorldPosition(new T.Vector3()); root.worldToLocal(p);
      var z=new T.Vector3(0,0,1).transformDirection(A.tool.matrixWorld).transformDirection(new T.Matrix4().copy(root.matrix).invert()); return [p.x,p.y,p.z,z.z*0.25]; }
    function solve(A,goal){ var q=A.q, it, i, k;
      for(it=0;it<12;it++){ var c=fk(A,q), e=[goal[0]-c[0],goal[1]-c[1],goal[2]-c[2],goal[3]-c[3]], J=[];
        if(Math.abs(e[0])+Math.abs(e[1])+Math.abs(e[2])+Math.abs(e[3])<2e-4) break;
        for(k=0;k<4;k++){ var q2=q.slice(); q2[IDX[k]]+=1e-3; var c2=fk(A,q2); J.push([(c2[0]-c[0])/1e-3,(c2[1]-c[1])/1e-3,(c2[2]-c[2])/1e-3,(c2[3]-c[3])/1e-3]); }
        /* damped least squares on the 4 by 4 system: dq = J^T (J J^T + l I)^-1 e, with J stored as columns */
        var M=[[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]], r, cc;
        for(r=0;r<4;r++) for(cc=0;cc<4;cc++){ for(k=0;k<4;k++) M[r][cc]+=J[k][r]*J[k][cc]; if(r===cc) M[r][cc]+=1e-4; }
        var y=gauss(M,e); for(k=0;k<4;k++){ var d=0; for(r=0;r<4;r++) d+=J[k][r]*y[r]; q[IDX[k]]+=Math.max(-0.35,Math.min(0.35,d)); } }
      fk(A,q); }
    function gauss(M,bv){ var n=4, A2=M.map(function(r,i){ return r.concat([bv[i]]); }), i, j, k;
      for(i=0;i<n;i++){ var m=i; for(j=i+1;j<n;j++) if(Math.abs(A2[j][i])>Math.abs(A2[m][i])) m=j; var t=A2[i]; A2[i]=A2[m]; A2[m]=t;
        for(j=i+1;j<n;j++){ var f=A2[j][i]/A2[i][i]; for(k=i;k<=n;k++) A2[j][k]-=f*A2[i][k]; } }
      var x=[0,0,0,0]; for(i=n-1;i>=0;i--){ var s2=A2[i][n]; for(j=i+1;j<n;j++) s2-=A2[i][j]*x[j]; x[i]=s2/A2[i][i]; } return x; }
    [['L',1],['R',-1]].forEach(function(a){ var id=a[0], A={side:a[1],j:[],meshes:[],q:REST.slice()}, node={};
      A.mount=new T.Group(); A.mount.position.set(0,0.30*a[1],0); root.add(A.mount);
      PIPER.links.forEach(function(l){ var body=new T.Group(); body.position.set(l.pos[0],l.pos[1],l.pos[2]); body.quaternion.copy(Q(l.quat));
        var jn=new T.Group(); body.add(jn); (l.parent?node[l.parent]:A.mount).add(body); node[l.name]=jn;
        if(l.type==='hinge') A.j.push(jn); if(l.type==='slide') jn.position.set(0,0,l.axis[2]*0.028*(l.name==='link7'?1:-1));
        part(GEO[l.name],jn,A.meshes).quaternion.copy(Q(l.gquat)); });
      A.tool=new T.Group(); A.tool.position.set(0,0,0.175); node.link6.add(A.tool);
      A.trail=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3()]),new T.LineDashedMaterial({color:0x1e567e,dashSize:0.018,gapSize:0.014})); root.add(A.trail);
      A.dot=new T.Mesh(new T.SphereGeometry(0.010,12,8),new T.MeshBasicMaterial({color:0x1e567e})); root.add(A.dot);
      A.arrows={}; A.grp=new T.Group(); root.add(A.grp);
      var UPV=new T.Vector3(0,1,0);
      function aim(m,pos,dv){ m.position.copy(pos); m.quaternion.setFromUnitVectors(UPV,dv); }
      Object.keys(DIRS).forEach(function(k){ var d=DIRS[k], dv=new T.Vector3(d[0],d[1],d[2]), mat=new T.MeshBasicMaterial({color:0x111111});
        var sh=new T.Mesh(new T.CylinderGeometry(0.0065,0.0065,0.12,12),mat), hd=new T.Mesh(new T.ConeGeometry(0.021,0.055,20),mat), hit=new T.Mesh(new T.CylinderGeometry(0.042,0.042,0.2,8),new T.MeshBasicMaterial({visible:false}));
        aim(sh,dv.clone().multiplyScalar(0.125),dv); aim(hd,dv.clone().multiplyScalar(0.205),dv); aim(hit,dv.clone().multiplyScalar(0.16),dv);
        hit.userData={arm:id,dir:k}; A.grp.add(sh); A.grp.add(hd); A.grp.add(hit); picks.push(hit); A.arrows[k]={mat:mat,tip:dv.clone().multiplyScalar(0.30)}; });
      A.rest=fk(A,A.q); arms[id]=A; });
    var az=0.30, elv=0.80, hover=null, target=new T.Vector3(0.26,0,0.20).applyMatrix4(root.matrix), last=-1;
    function frame(prog){
      ['L','R'].forEach(function(id){ var A=arms[id], mv=(dir!=='hold'&&arm===id), g=A.rest.slice();
        if(mv){ var d=DIRS[dir]; for(var k=0;k<3;k++) g[k]+=d[k]*0.13*prog; }
        if(prog<last||!mv) A.q=REST.slice();
        solve(A,g); var c=fk(A,A.q); A.grp.position.set(c[0],c[1],c[2]);
        A.meshes.forEach(function(m){ m.material=mv?TINT:GREY; });
        A.trail.visible=A.dot.visible=mv&&prog>0.02; A.trail.geometry.setFromPoints([new T.Vector3(A.rest[0],A.rest[1],A.rest[2]),A.grp.position.clone()]); A.trail.computeLineDistances(); A.dot.position.set(A.rest[0],A.rest[1],A.rest[2]);
        Object.keys(A.arrows).forEach(function(k){ var on=(mv&&dir===k), hv=(hover&&hover.arm===id&&hover.dir===k); A.arrows[k].mat.color.set(on||hv?0x1e567e:0x111111); }); });
      last=prog;
      var D=2.05; cam.position.set(target.x+D*Math.cos(elv)*Math.sin(az),target.y+D*Math.sin(elv),target.z+D*Math.cos(elv)*Math.cos(az)); cam.lookAt(target);
      scene3.updateMatrixWorld(true); rnd.render(scene3,cam);
      if(hover){ var A2=arms[hover.arm], p=A2.arrows[hover.dir].tip.clone().add(A2.grp.position).applyMatrix4(root.matrix).project(cam);
        tip.textContent=DIRS[hover.dir][3]; tip.style.left=((p.x+1)/2*W)+'px'; tip.style.top=((1-p.y)/2*H)+'px'; tip.hidden=false; } else tip.hidden=true;
    }
    /* pointer: click an arrow, drag to turn the view */
    var ray=new T.Raycaster(), el3=rnd.domElement, down=null;
    function hitAt(e){ var r=el3.getBoundingClientRect(); ray.setFromCamera(new T.Vector2((e.clientX-r.left)/r.width*2-1,-((e.clientY-r.top)/r.height*2-1)),cam);
      var h=ray.intersectObjects(picks,false); return h.length?h[0].object.userData:null; }
    el3.addEventListener('pointerdown',function(e){ down={x:e.clientX,y:e.clientY,az:az,el:elv,moved:false}; el3.setPointerCapture(e.pointerId); });
    el3.addEventListener('pointermove',function(e){
      if(down){ var dx=e.clientX-down.x, dy=e.clientY-down.y; if(Math.abs(dx)+Math.abs(dy)>5) down.moved=true;
        if(down.moved){ az=Math.max(-1.3,Math.min(1.3,down.az-dx*0.008)); elv=Math.max(0.10,Math.min(1.3,down.el+dy*0.008)); frame(R3.prog); } return; }
      var h=hitAt(e), ch=(h?h.arm+h.dir:'')!==(hover?hover.arm+hover.dir:''); hover=h; el3.style.cursor=h?'pointer':'grab'; if(ch) frame(R3.prog); });
    el3.addEventListener('pointerup',function(e){ var d=down; down=null; if(d&&!d.moved){ var h=hitAt(e); if(h){ arm=h.arm; dir=h.dir; load(); } } });
    el3.addEventListener('pointerleave',function(){ if(hover){ hover=null; frame(R3.prog); } });
    window.__imRobot={arms:arms,fk:fk};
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
