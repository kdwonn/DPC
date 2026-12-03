/* Motivation: the hidden-bar clip. Two shapes bounce in a box; a gray panel hides whether a reflecting bar stands behind it.
   The eight observed frames are the same in both clips; after them the square either passes through or bounces back.
   Positions (x, y) of the square and the disk for 24 frames; the two clips share frames 0 to 7. */
(function(){
  const host=document.getElementById('mv-bb');if(!host)return;
  const SQ=[[116,31],[112,29],[108,27],[104,26],[100,24],[96,22],[92,21],[89,19],[85,17],[81,16],[77,14]];
  const DISK=[[82,84],[82,89],[83,94],[83,99],[84,104],[85,109],[85,114],[86,117],[86,112],[87,107],[87,102],[88,97],[88,92],[89,87],[90,82],[90,77],[91,72],[91,67],[92,62],[92,57],[93,52],[93,47],[94,42],[95,37]];
  const PASS=SQ.concat([[73,12],[69,11],[65,11],[61,13],[57,14],[54,16],[50,18],[46,19],[42,21],[38,23],[34,24],[30,26],[26,28]]);
  const BACK=SQ.concat([[77,12],[81,11],[85,11],[89,13],[93,14],[96,16],[100,18],[104,19],[108,21],[112,23],[116,24],[116,26],[112,28]]);
  const T=24,CTX=8,PX=264,S=PX/128;
  const panes=[['A bar is behind the panel',BACK,true],['No bar',PASS,false]].map(([name,sq,bar])=>{
    const d=document.createElement('div');d.className='mv-pane';
    d.innerHTML='<canvas width="'+PX+'" height="'+PX+'"></canvas><div class="mv-tl">'+Array.from({length:T},(_,i)=>'<i'+(i<CTX?' class="o"':'')+'></i>').join('')+'</div><p><span></span><b>'+name+'</b></p>';
    host.appendChild(d);return{c:d.querySelector('canvas').getContext('2d'),tl:[...d.querySelectorAll('.mv-tl i')],lab:d.querySelector('span'),nm:d.querySelector('b'),sq,bar};});
  const at=(seq,t)=>{const i=Math.min(T-1,Math.floor(t)),j=Math.min(T-1,i+1),u=t-i;return[seq[i][0]+(seq[j][0]-seq[i][0])*u,seq[i][1]+(seq[j][1]-seq[i][1])*u]};
  function draw(t){for(const p of panes){const c=p.c;c.fillStyle='#141414';c.fillRect(0,0,PX,PX);
      const s=at(p.sq,t),k=at(DISK,t);c.fillStyle='rgb(200,50,50)';c.fillRect((s[0]-10)*S,(s[1]-10)*S,20*S,20*S);
      c.fillStyle='rgb(50,180,250)';c.beginPath();c.arc(k[0]*S,k[1]*S,10*S,0,7);c.fill();
      c.fillStyle='rgb(110,112,120)';c.fillRect(42*S,0,44*S,PX);
      const seen=t<CTX-1+.5;
      if(p.bar&&!seen){c.strokeStyle='#fff';c.lineWidth=2;c.setLineDash([5,5]);c.beginPath();c.moveTo(65*S,0);c.lineTo(65*S,PX);c.stroke();c.setLineDash([])}
      p.tl.forEach((e,i)=>e.classList.toggle('on',i<=t));p.lab.textContent=seen?'Observed':'Future';p.nm.style.visibility=seen?'hidden':'visible';}}
  if(matchMedia('(prefers-reduced-motion: reduce)').matches){draw(T-1);return}
  window.__mvDraw=draw;const t0=performance.now();
  (function loop(n){if(!window.__mvFreeze){const u=((n-t0)/1000*6)%(T+9);draw(Math.max(0,Math.min(T-1,u)))}requestAnimationFrame(loop)})(t0);
})();
