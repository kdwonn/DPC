/* Wordmark animation (click the logo to replay). MODE below picks the version; the page ships with 'crisp'.
   D and P, the context, are cards that flip through random letters and digits, fast at first and slower as the C denoises,
   and land on D and P when the C is fully denoised. No divider, no half states: a card always shows one whole character.
   C, the future frame, carries grid-wise binary noise: a cell is either resolved or a coin flip (black or white), and a cell
   is resolved once the denoising progress 1 - tau passes its own threshold, i.e. the forward noising played backward.
   "crisp": a resolved cell shows that piece of the real glyph, so the animation ends exactly on the plain letters.
   "pixel": every letter is quantized to the grid, and the logo stays pixel art after the animation. */
(function(){
  var m=document.getElementById('dpc-mark'); if(!m||!document.createElement('canvas').getContext) return;
  var EL=['mk-d','mk-p','mk-c'].map(function(id){return document.getElementById(id);}); if(!EL[0]||!EL[1]||!EL[2]) return;
  var ROWS=16, STEPS=18, STEP_MS=90, HOLD_STEPS=5, FADE_MS=160, PAD=24, busy=false, cv=null;
  var CHARS='ABEFGHKLNRSTUXYZ0234568', LAND=[STEPS+1,STEPS];
  var MODE='crisp';   /* 'crisp' ends on the plain logo; 'pixel' keeps the logo as pixel art */
  var mode=MODE;
  function glyph(el,mr,dpr){
    var cr=el.getBoundingClientRect(), cs=getComputedStyle(el), w=Math.ceil(cr.width), h=Math.ceil(cr.height);
    var hi=document.createElement('canvas'); hi.width=Math.round(w*dpr); hi.height=Math.round(h*dpr); var o=hi.getContext('2d');
    var font=cs.fontStyle+' '+cs.fontWeight+' '+parseFloat(cs.fontSize)+'px '+cs.fontFamily;
    o.setTransform(dpr,0,0,dpr,0,0); o.font=font; o.textBaseline='alphabetic'; o.fillStyle=cs.color;
    var rg=document.createRange(); rg.selectNodeContents(el); var tm=o.measureText(el.textContent);
    if(!(tm.fontBoundingBoxAscent>0)) return null;
    var pl=parseFloat(cs.paddingLeft)||0, base=rg.getBoundingClientRect().top+tm.fontBoundingBoxAscent-cr.top;
    o.fillText(el.textContent,pl,base);
    var lo=document.createElement('canvas'); lo.width=w; lo.height=h; var z=lo.getContext('2d'); z.drawImage(hi,0,0,w,h);
    var a=z.getImageData(0,0,w,h).data, x0=w,x1=0,y0=h,y1=0,x,y;
    for(y=0;y<h;y++) for(x=0;x<w;x++) if(a[(y*w+x)*4+3]>128){ if(x<x0)x0=x; if(x>x1)x1=x; if(y<y0)y0=y; if(y>y1)y1=y; }
    if(x1<=x0||y1<=y0) return null;
    return {a:a,w:w,hi:hi,x0:x0,y0:y0,W:x1-x0+1,H:y1-y0+1,left:Math.round(cr.left-mr.left+x0),top:Math.round(cr.top-mr.top+y0),
            ox:cr.left-mr.left+pl,by:cr.top-mr.top+base,font:font,ch:el.textContent,ink:cs.color,cg:{}};
  }
  /* binary grid from an alpha image whose origin is (ax,ay) and row length aw; cells tile the ink box exactly */
  function cells(q,a,aw,ax,ay){
    var t=[],r,c,x,y,n,k;
    for(r=0;r<q.rows;r++) for(c=0;c<q.cols;c++){ n=0;k=0;
      for(y=ay+q.ys[r];y<ay+q.ys[r+1];y+=2) for(x=ax+q.xs[c];x<ax+q.xs[c+1];x+=2){ k++; if(a[(y*aw+x)*4+3]>128)n++; }
      t.push(n*2>k?1:0); }
    return t;
  }
  function grid(g,rows){
    var cols=Math.max(1,Math.round(g.W/(g.H/rows))), q={rows:rows,cols:cols,xs:[],ys:[]},c,r;
    for(c=0;c<=cols;c++) q.xs.push(Math.round(c*g.W/cols)); for(r=0;r<=rows;r++) q.ys.push(Math.round(r*g.H/rows));
    q.t=cells(q,g.a,g.w,g.x0,g.y0); return q;
  }
  /* pixel version of any character, stretched to fill the letter's ink box */
  function charGrid(g,q,ch){
    if(ch===g.ch) return q.t; if(g.cg[ch]) return g.cg[ch];
    var cvs=document.createElement('canvas'); cvs.width=g.W; cvs.height=g.H; var z=cvs.getContext('2d');
    z.font=g.font; z.textBaseline='alphabetic'; var tm=z.measureText(ch);
    var l=tm.actualBoundingBoxLeft, rt=tm.actualBoundingBoxRight, as=tm.actualBoundingBoxAscent, de=tm.actualBoundingBoxDescent;
    z.setTransform(g.W/Math.max(1,l+rt),0,0,g.H/Math.max(1,as+de),0,0); z.fillText(ch,l,as);
    return g.cg[ch]=cells(q,z.getImageData(0,0,g.W,g.H).data,g.W,0,0);
  }
  /* flip times of a card, counted back from its landing: long gaps near the end, one flip per step at the start */
  function schedule(land,target){
    var gaps=[3,2.5,2,1.5,1.5], t=land, f=[], i=0, prev=target, c;
    f.push({t:t,c:target});
    while(t>-HOLD_STEPS-1){ t-=(i<gaps.length?gaps[i++]:1); do{ c=CHARS.charAt(Math.floor(Math.random()*CHARS.length)); }while(c===prev||c===target); f.push({t:t,c:c}); prev=c; }
    return f.reverse();
  }
  function run(instant){
    if(busy) return; var dpr=window.devicePixelRatio||1, mr=m.getBoundingClientRect(), G=EL.map(function(e){return glyph(e,mr,dpr);});
    if(!G[0]||!G[1]||!G[2]) return; busy=true;
    var W=Math.ceil(mr.width)+2*PAD, H=Math.ceil(mr.height)+2*PAD, pixel=(mode==='pixel');
    if(!cv){ cv=document.createElement('canvas'); cv.id='mk-grid'; m.appendChild(cv); }
    cv.width=Math.round(W*dpr); cv.height=Math.round(H*dpr); cv.style.width=W+'px'; cv.style.height=H+'px'; cv.style.left=-PAD+'px'; cv.style.top=-PAD+'px';
    cv.style.transition='none'; cv.style.opacity='1'; cv.style.display='block';
    var x=cv.getContext('2d'), Q=G.map(function(g){return grid(g,ROWS);}), END=STEPS+2, k=instant?END:-HOLD_STEPS, coin=[], coinK=null;
    var thrC=Q[2].t.map(function(){return Math.random();});
    var F=[0,1].map(function(j){ return schedule(LAND[j],G[j].ch); });
    function rect(g,q,i){ var c=i%q.cols, r=(i-c)/q.cols; x.fillRect(PAD+g.left+q.xs[c],PAD+g.top+q.ys[r],q.xs[c+1]-q.xs[c],q.ys[r+1]-q.ys[r]); }
    function card(g,q,f,k){
      var i=0; while(i+1<f.length&&f[i+1].t<=k) i++; var ch=f[i].c, t, n;
      if(pixel){ t=charGrid(g,q,ch); for(n=0;n<t.length;n++) if(t[n]) rect(g,q,n); return; }
      x.save(); x.font=g.font; x.textBaseline='alphabetic';
      if(ch===g.ch){ x.textAlign='left'; x.fillText(ch,PAD+g.ox,PAD+g.by); }
      else { var w=x.measureText(ch).width; x.textAlign='center'; x.translate(PAD+g.left+g.W/2,PAD+g.by); x.scale(Math.min(1,g.W*1.06/w),1); x.fillText(ch,0,0); }
      x.restore();
    }
    function target(g,q,pc,k){
      for(var i=0;i<q.t.length;i++){
        if(!(k>0&&thrC[i]<pc)){ if(coin[i]) rect(g,q,i); continue; }
        if(pixel){ if(q.t[i]) rect(g,q,i); continue; }
        var c=i%q.cols, r=(i-c)/q.cols, sx=g.x0+q.xs[c], sy=g.y0+q.ys[r], sw=q.xs[c+1]-q.xs[c], sh=q.ys[r+1]-q.ys[r];
        x.drawImage(g.hi,sx*dpr,sy*dpr,sw*dpr,sh*dpr,PAD+g.left+q.xs[c],PAD+g.top+q.ys[r],sw,sh);
      }
    }
    function prog(k){ var u=Math.min(1,Math.max(0,k)/STEPS); return k>=STEPS?1.01:u*u*(3-2*u); }
    function draw(k){
      var kk=Math.floor(k), i;
      if(kk!==coinK){ coinK=kk; for(i=0;i<Q[2].t.length;i++) coin[i]=Math.random()<.5; }
      x.setTransform(dpr,0,0,dpr,0,0); x.clearRect(0,0,W,H); x.fillStyle=G[2].ink;
      card(G[0],Q[0],F[0],k); card(G[1],Q[1],F[1],k); target(G[2],Q[2],prog(k),k);
    }
    function finish(){
      if(pixel){ busy=false; return; }                      /* the pixel logo stays on the canvas */
      EL.forEach(function(e){ e.style.color=''; }); cv.style.transition='opacity '+FADE_MS+'ms linear'; cv.style.opacity='0';
      setTimeout(function(){ cv.style.display='none'; busy=false; },FADE_MS+40);
    }
    EL.forEach(function(e){ e.style.color='transparent'; }); draw(k);
    if(instant){ finish(); return; }
    setTimeout(function tick(){ k+=.5; draw(k); if(k<END) setTimeout(tick,STEP_MS/2); else setTimeout(finish,pixel?0:120); },STEP_MS/2);
  }
  var still=!!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches);
  m.addEventListener('click',function(){ run(still); });
  function first(){ if(still){ if(mode==='pixel') run(true); } else run(false); }
  if(document.fonts&&document.fonts.ready) document.fonts.ready.then(first); else first();
})();
