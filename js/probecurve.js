/* Action-probe curve, drawn as SVG: validation position error (cm) against the training samples the probe has seen
   (millions), one line per frozen encoder. The lines draw from left to right when the chart scrolls into view;
   moving the pointer over the chart reads out both values at the nearest evaluation. */
(function(){
  var el=document.querySelector('[data-pcurve]'); if(!el) return;
  var X=[0.128,0.256,0.384,0.512,0.640,0.768,0.896,1.024,1.152,1.280,1.408,1.536];
  var S=[{k:'dino',name:'DINOv3',y:[5.89,5.19,4.50,4.27,4.06,4.02,3.90,3.80,3.72,3.65,3.62,3.59]},
         {k:'dpc',name:'DPC',y:[5.33,4.28,3.97,3.78,3.52,3.43,3.32,3.24,3.12,3.06,3.02,3.01]}];
  var W=400,H=186,L=30,R=44,T=22,B=30,x0=0,x1=1.6,y0=2,y1=6;
  function px(x){return L+(x-x0)/(x1-x0)*(W-L-R);} function py(y){return H-B-(y-y0)/(y1-y0)*(H-T-B);}
  var s='<svg viewBox="0 0 '+W+' '+H+'" xmlns="http://www.w3.org/2000/svg">';
  [3,4,5].forEach(function(v){s+='<line class="g" x1="'+L+'" x2="'+(W-R)+'" y1="'+py(v)+'" y2="'+py(v)+'"/>';});
  [2,3,4,5].forEach(function(v){s+='<text class="t" x="'+(L-6)+'" y="'+(py(v)+3.5)+'" text-anchor="end">'+v+'</text>';});
  [0,0.5,1,1.5].forEach(function(v){s+='<line class="ax" x1="'+px(v)+'" x2="'+px(v)+'" y1="'+(H-B)+'" y2="'+(H-B+4)+'"/><text class="t" x="'+px(v)+'" y="'+(H-B+15)+'" text-anchor="middle">'+v+'</text>';});
  s+='<line class="ax" x1="'+L+'" x2="'+L+'" y1="'+T+'" y2="'+(H-B)+'"/><line class="ax" x1="'+L+'" x2="'+(W-R)+'" y1="'+(H-B)+'" y2="'+(H-B)+'"/>';
  s+='<text class="lab" x="'+L+'" y="11">Position error (cm)</text><text class="lab" x="'+(W-R)+'" y="'+(H-3)+'" text-anchor="end">Samples seen (M)</text>';
  S.forEach(function(q){
    var d=q.y.map(function(y,i){return (i?'L':'M')+px(X[i]).toFixed(1)+' '+py(y).toFixed(1);}).join('');
    s+='<g class="'+q.k+'"><path class="ln" pathLength="1" d="'+d+'"/>';
    q.y.forEach(function(y,i){s+='<rect class="pt" style="--i:'+i+'" x="'+(px(X[i])-2.6).toFixed(1)+'" y="'+(py(y)-2.6).toFixed(1)+'" width="5.2" height="5.2"/>';});
    var n=q.y.length-1; s+='<text class="end" x="'+(px(X[n])+8)+'" y="'+(py(q.y[n])+4)+'">'+q.y[n].toFixed(2)+'</text></g>';
  });
  s+='<text class="key dino" x="'+(W-R)+'" y="'+(T+10)+'" text-anchor="end">DINOv3</text><text class="key dpc" x="'+(W-R)+'" y="'+(T+24)+'" text-anchor="end">DPC</text>';
  s+='<g class="hov" style="display:none"><line class="hl" y1="'+T+'" y2="'+(H-B)+'"/><rect class="hb" y="'+(T+34)+'" width="92" height="32"/><text class="ht dino" y="'+(T+47)+'"></text><text class="ht dpc" y="'+(T+60)+'"></text></g></svg>';
  el.innerHTML=s;
  var svg=el.firstChild, hov=svg.querySelector('.hov'), hl=hov.querySelector('.hl'), hb=hov.querySelector('.hb'), ht=hov.querySelectorAll('.ht');
  svg.addEventListener('pointermove',function(e){
    var r=svg.getBoundingClientRect(), x=(e.clientX-r.left)/r.width*W, i=0, best=1e9;
    X.forEach(function(v,j){var d=Math.abs(px(v)-x); if(d<best){best=d;i=j;}});
    var cx=px(X[i]), bx=Math.min(cx+6,W-R-92); hov.style.display=''; hl.setAttribute('x1',cx); hl.setAttribute('x2',cx); hb.setAttribute('x',bx);
    ht[0].setAttribute('x',bx+6); ht[1].setAttribute('x',bx+6); ht[0].textContent='DINOv3 '+S[0].y[i].toFixed(2); ht[1].textContent='DPC    '+S[1].y[i].toFixed(2);
  });
  svg.addEventListener('pointerleave',function(){hov.style.display='none';});
  if(!('IntersectionObserver' in window)||(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches)) return;
  el.classList.add('pre');
  var io=new IntersectionObserver(function(es){ if(es[0].isIntersecting){ io.disconnect(); void el.offsetWidth; el.classList.remove('pre'); } },{threshold:.4});
  io.observe(el);
})();
