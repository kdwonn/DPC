/* Predictive-coding panel in the site's design system.
   Colour rule: noise is black and grey characters (0 and 1); everything the encoder writes, and every latent denoised
   towards it, is blue characters. No third colour. Every pane plays as a clip: the context panes run 24, 16 and 8 frames behind the target.
   PCPlay.mount(canvas, spriteSheetImage) */
(function(){
  var INK='#111111',ACC='#1e567e',TINT='#dce7ee',SOFT='#bcbec1',NOISE='#8b8b8b',MUTE='#6b6f73';
  var MONO='"iA Writer Mono S",ui-monospace,Menlo,monospace',SANS='"Libre Franklin",Arial,sans-serif',RAMP='.:;-=+i*ctfxLCoO8#%@';
  var DUR=[5.2,4.2,3.2,2.8,2.8,3.8],Q=[0,.22,.45,.66,.85,1];
  function dec(b){var s=atob(b),a=new Uint8Array(s.length),i;for(i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return a}
  function rnd(s){var x=s|0||1;return function(){x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}}
  function ss(a,b,v){v=(v-a)/(b-a);v=v<0?0:v>1?1:v;return v*v*(3-2*v)}
  window.PCPlay={mount:function(cv,sheet){
    var d=window.PCPLAY,R=d.R,C=d.C,N=R*C,W=+cv.getAttribute('data-w'),H=+cv.getAttribute('data-h'),c=cv.getContext('2d'),i;cv.width=W*2;cv.height=H*2;
    var GG=dec(d.g),MM=dec(d.m),fr=[],g=rnd(91),A=new Float32Array(N),B=new Float32Array(N),D=new Float32Array(N);for(i=0;i<N;i++){A[i]=g();B[i]=g();D[i]=g()}
    for(i=0;i<d.n;i++)fr.push({g:GG.subarray(i*N,(i+1)*N),m:MM.subarray(i*N,(i+1)*N)});
    var FPS=8,LAG=8,F0=3*LAG,SPAN=d.n-F0,HOLD=1.5,snap=null;
    function now_(clock){var t=clock%(SPAN/FPS+HOLD);return Math.min(d.n-1,F0+Math.floor(t*FPS))}
    function photo(f,x,y){if(sheet&&sheet.complete&&sheet.naturalWidth)c.drawImage(sheet,(f%d.per)*d.iw,Math.floor(f/d.per)*d.ih,d.iw,d.ih,x,y,PW,PH);else{c.fillStyle=SOFT;c.fillRect(x,y,PW,PH)}}
    function good(k,q){return A[k]<.08+.92*q||q>=1}
    var ERR=Q.map(function(q){var w=0,t=0,f,z;for(f=F0;f<d.n;f++)for(z=0;z<N;z++)if(fr[f].m[z]>100){t++;if(!good(z,q))w++}return w/t});
    function glyph(v){return RAMP[Math.min(RAMP.length-1,Math.floor(v/256*RAMP.length))]}
    function strong(v){return RAMP[Math.max(12,Math.min(RAMP.length-1,Math.floor(v/256*RAMP.length)))]}
    var PW=154,PH=106,X=[0,162,324],GW=478,TX=530,YF=40,YB=YF+PH+6,BH=20,YA=YB+BH+6;
    function cx(x,j){return x+j*PW/C}
    function cy(r){return YA+r*PH/R}
    function txt(s,x,y,col,al,f){c.font=f;c.fillStyle=col;c.textAlign=al||'left';c.textBaseline='alphabetic';c.fillText(s,x,y)}
    function chip(s,xr,y,fill){c.font='400 11.5px '+MONO;var w=c.measureText(s).width+14,x=xr-w;if(fill){c.fillStyle=ACC;c.fillRect(x,y,w,18);c.fillStyle='#fff'}
      else{c.save();c.beginPath();c.rect(x,y,w,18);c.clip();c.strokeStyle=SOFT;c.lineWidth=1;c.beginPath();for(var k=-18;k<w;k+=5){c.moveTo(x+k,y+18);c.lineTo(x+k+18,y)}c.stroke();c.restore();c.strokeStyle=INK;c.lineWidth=1;c.strokeRect(x+.5,y+.5,w-1,17);c.fillStyle=INK}
      c.textAlign='left';c.textBaseline='middle';c.fillText(s,x+7,y+9.5)}
    function arrow(x0,x1,y,on){var s=x1>x0?1:-1,col=on?INK:SOFT;c.strokeStyle=c.fillStyle=col;c.lineWidth=on?3:1.5;c.beginPath();c.moveTo(x0,y);c.lineTo(x1-s*6,y);c.stroke();c.beginPath();c.moveTo(x1,y);c.lineTo(x1-s*9,y-5.5);c.lineTo(x1-s*9,y+5.5);c.fill()}
    function type(){c.font='700 '+Math.min(PH/R*1.16,PW/C*1.68)+'px '+MONO;c.textAlign='center';c.textBaseline='middle'}
    function draw(n,p,clock){
      var q=Q[n],last=n===5,k,j,r0=rnd(1+Math.floor(clock*12)*7919),f=now_(clock),T=fr[f],qn=last?1:Q[n+1],cw=PW/C,ch=PH/R;
      c.setTransform(2,0,0,2,0,0);c.globalAlpha=1;c.clearRect(0,0,W,H);
      var den=last?ss(.05,.45,p):ss(.06,.32,p),err=last?0:ss(.33,.38,p),fly=last?0:ss(.46,.66,p),hit=last?0:ss(.58,.66,p)*(1-ss(.7,.74,p)),wr=last?0:ss(.7,.92,p);
      /* headings under 2 px rules, as in the rest of the page */
      c.fillStyle=INK;c.fillRect(0,0,GW,2);c.fillRect(TX,0,PW,2);
      txt('Context',0,26,INK,'left','800 19px '+SANS);chip('previous frames',GW,11,true);txt('Target',TX,26,INK,'left','800 19px '+SANS);chip('next frame',TX+PW,11,false);
      c.imageSmoothingQuality='high';for(j=0;j<3;j++)photo(f-(3-j)*LAG,X[j],YF);photo(f,TX,YF);
      /* the encoder: the page's black bar, on the context side only */
      c.fillStyle=hit>.4?'#fff':'#000';c.fillRect(0,YB,GW,BH);if(hit>.4){c.strokeStyle='#000';c.lineWidth=2;c.strokeRect(1,YB+1,GW-2,BH-2)}txt('Encoder',8,YB+15,hit>.4?'#000':'#fff','left','800 14px '+SANS);
      /* encoder output: blue characters on the page's blue tint */
      for(j=0;j<3;j++){c.fillStyle=TINT;c.fillRect(X[j],YA,PW,PH)}type();c.fillStyle=ACC;
      for(j=0;j<3;j++)for(k=0;k<N;k++){var P=fr[f-(3-j)*LAG],now=(k%C)/C<wr*1.03&&wr>0?qn:q,M=P.m[k]>100,x=cx(X[j],k%C)+cw/2,y=cy(Math.floor(k/C))+ch/2;
        if(M&&good(k,now))c.fillText(strong(P.g[k]),x,y);else if(M||B[k]>now)c.fillText(M?'.':glyph(P.g[k]),x,y)}
      if(wr>0&&wr<1)for(j=0;j<3;j++){c.fillStyle=ACC;c.fillRect(X[j]+PW*wr-1,YA,2,PH)}
      /* target: black and grey 0s and 1s; a character turns blue once the context explains it */
      type();for(k=0;k<N;k++){var m=T.m[k]>100,ok=!m||good(k,q),X0=cx(TX,k%C),Y0=cy(Math.floor(k/C)),v=r0();
        if(D[k]>den*1.01||!ok){if(!ok&&fly>0)c.globalAlpha=.2;c.fillStyle=(!ok&&err>.5)||D[k]<.5?INK:NOISE;c.fillText(v<.5?'0':'1',X0+cw/2,Y0+ch/2);c.globalAlpha=1}
        else if(m||B[k]>q){c.fillStyle=ACC;c.fillText(m?strong(T.g[k]):glyph(T.g[k]),X0+cw/2,Y0+ch/2)}}
      c.strokeStyle=INK;c.lineWidth=2;c.strokeRect(TX-1,YA-1,PW+2,PH+2);
      /* what stays noise goes back to the encoder */
      var fwd=p<(last?.45:.32),back=err>0&&wr===0,gx0=GW+6,gx1=TX-8;arrow(gx0,gx1,YA+30,fwd);arrow(gx1,gx0,YA+72,back);
      txt('denoise',(gx0+gx1)/2,YA+20,fwd?INK:MUTE,'center','400 10px '+MONO);txt('error',(gx0+gx1)/2,YA+90,back?INK:MUTE,'center','400 10px '+MONO);
      if(fly<=0||snap===null)snap=T;                       /* the cells that fly are the ones left when the flight starts */
      if(fly>0&&wr===0)for(k=0;k<N;k++)if(snap.m[k]>100&&!good(k,q)){var lag=D[k]*.35,t=ss(lag,lag+.65,fly),ax=cx(TX,k%C),ay=cy(Math.floor(k/C)),ex=GW*(.14+.84*B[k]),ey=YB+BH/2-ch/2;type();
        if(t<.98){var fy=ay+(ey-ay)*t+22*Math.sin(Math.PI*t)+ch/2;c.fillStyle=fy<YB+BH?'#ffffff':INK;c.fillText(D[k]<.5?'0':'1',ax+(ex-ax)*t+cw/2,fy)}}
      /* captions */
      var yc=YA+PH+15;for(j=0;j<3;j++)txt('t−'+(3-j),X[j],yc,INK,'left','400 11px '+MONO);txt('encoder output',GW,yc,ACC,'right','400 11px '+MONO);txt('t',TX,yc,INK,'left','400 11px '+MONO);txt(last&&den>=1?'denoised':'noise',TX+PW,yc,last&&den>=1?ACC:INK,'right','400 11px '+MONO);
      var s=last?(den<1?'A better context explains the next frame.':'The encoder now keeps what the next frame depends on.'):p<.33?'Denoise the next frame from the context alone.':p<.46?'What the context cannot explain stays noise.':p<.7?'That error teaches the encoder.':'The encoder writes a better context.';
      txt(s,0,H-5,INK,'left','800 17px '+SANS);
      var bw=12,bx=TX+PW-87,by=H-3;for(k=0;k<=n;k++){
        var h=Math.max(1.5,ERR[k]*20*(k===n&&!last?ss(.33,.42,p):1));c.fillStyle=k===n?INK:SOFT;if(k<n||last||p>.33)c.fillRect(bx+k*(bw+3),by-h,bw,h)}
      c.fillStyle=INK;c.fillRect(bx,by,87,1.5);txt('error',bx-7,H-5,MUTE,'right','400 11px '+MONO);
    }
    var n=0,p=0,prev=null,clock=0,dead=false,frozen=false,still=!!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches);
    function onScreen(){var r=cv.getBoundingClientRect();return r.width>0&&r.bottom>0&&r.top<(window.innerHeight||0)}
    function tick(t){if(dead)return;if(!onScreen()){prev=null;requestAnimationFrame(tick);return}if(!frozen){var dt=prev===null?0:Math.min(.1,(t-prev)/1000);prev=t;if(still){n=5;p=1}else{clock+=dt;p+=dt/DUR[n];if(p>=1){p=0;n=(n+1)%6}}draw(n,p,clock)}requestAnimationFrame(tick)}
    var ready=document.fonts&&document.fonts.load?Promise.all(['700 12px "iA Writer Mono S"','400 11px "iA Writer Mono S"','800 19px "Libre Franklin"'].map(function(f){return document.fonts.load(f)})).catch(function(){}):Promise.resolve();
    /* start when the fonts are ready, or after 1.5 s if they never report: the panel must not wait for them forever */
    var started=false;function start(){if(started)return;started=true;requestAnimationFrame(tick)}ready.then(start);setTimeout(start,1500);
        var e={stop:function(){dead=true},shot:function(v,t){frozen=true;n=Math.floor(v);draw(n,v-n,t)},act:function(){}};(window.__pc=window.__pc||[]).push(e);return e}};
})();
/* Site mount: the canvas and its sprite sheet are marked in the page. */
(function(){var cv=document.querySelector('[data-pcplay]'),im=document.querySelector('[data-pcplay-sheet]');if(!cv||!im||!window.PCPLAY)return;
  function go(){window.PCPlay.mount(cv,im)} if(im.complete)go();else{im.addEventListener('load',go);im.addEventListener('error',go)}})();
