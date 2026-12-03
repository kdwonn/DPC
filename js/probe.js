/* Action probe examples. The video is the clock: every frame of the clip maps to one point of the true
   end-effector path and one point of each probe's prediction, drawn in two 3D views that rotate together. */
(function(){
var D=window.DPC_PROBE,root=document.querySelector('[data-pb]');
if(!D||!root)return;
var q=function(s){return root.querySelector(s)};
var video=q('[data-pb-video]'),tabs=q('[data-pb-tabs]'),title=q('[data-pb-title]'),count=q('[data-pb-count]'),
    playB=q('[data-pb-play]'),bar=q('[data-pb-time]'),fill=bar.querySelector('i');
var views=[{key:'dino',col:'#767676'},{key:'dpc',col:getComputedStyle(root).getPropertyValue('--pred-frame').trim()||'#1a3190'}];
views.forEach(function(v){v.cv=q('[data-pb-c="'+v.key+'"]');v.ctx=v.cv.getContext('2d');v.err=q('[data-pb-err="'+v.key+'"]');});
/* view: the direction the virtual camera looks along, as a heading in the robot base frame (yaw, from +x toward +y)
   and a downward tilt. A clip starts at the pose of its left exterior camera, so the 3D view matches that video pane. */
var clip=null,yaw=1.2,pitch=0.5,frame=-1,dirty=true,wantPlay=true,inView=false,C=D.chunk;

function pick(i){
  clip=D.clips[i];
  [].forEach.call(tabs.children,function(b,j){b.setAttribute('aria-pressed',j===i?'true':'false')});
  title.textContent=clip.task;
  var all=clip.truth.concat(clip.dino,clip.dpc),lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9];
  all.forEach(function(p){for(var k=0;k<3;k++){if(p[k]<lo[k])lo[k]=p[k];if(p[k]>hi[k])hi[k]=p[k];}});
  clip.lo=lo;clip.hi=hi;clip.mid=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,(lo[2]+hi[2])/2];
  clip.mid[2]-=1.5;clip.rad=0;all.forEach(function(p){clip.rad=Math.max(clip.rad,Math.hypot(p[0]-clip.mid[0],p[1]-clip.mid[1],p[2]-clip.mid[2]));});clip.rad=Math.max(clip.rad,12);
  bar.querySelectorAll('b').forEach(function(b){b.remove()});
  for(var c=C;c<clip.frames;c+=C){var t=document.createElement('b');t.style.left=(100*c/clip.frames)+'%';bar.appendChild(t);}
  if(clip.cam){yaw=clip.cam.yaw;pitch=clip.cam.tilt;}
  video.poster='assets/probe/'+clip.id+'.jpg';video.src='assets/probe/'+clip.id+'.mp4';
  frame=-1;dirty=true;sync();
}
function sync(){if(wantPlay&&inView){var p=video.play();if(p&&p.catch)p.catch(function(){});}else video.pause();
  playB.textContent=wantPlay?'Pause':'Play';}

function draw(v,f){
  var cv=v.cv,ctx=v.ctx,dpr=Math.min(window.devicePixelRatio||1,2),w=cv.clientWidth,h=cv.clientHeight;
  if(!w)return;
  if(cv.width!==Math.round(w*dpr)||cv.height!==Math.round(h*dpr)){cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr);}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  var cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),m=clip.mid,s=Math.min(w,h)*0.40/clip.rad;
  /* screen right = (sin yaw, -cos yaw, 0); screen up = (cos yaw sin tilt, sin yaw sin tilt, cos tilt) */
  function P(p){var x=p[0]-m[0],y=p[1]-m[1],z=p[2]-m[2],u=x*sy-y*cy,d=x*cy+y*sy;return[w/2+u*s,h/2+4-(z*cp+d*sp)*s];}
  function line(pts,col,lw,a){if(pts.length<2)return;ctx.beginPath();pts.forEach(function(p,i){var r=P(p);i?ctx.lineTo(r[0],r[1]):ctx.moveTo(r[0],r[1]);});
    ctx.strokeStyle=col;ctx.lineWidth=lw;ctx.globalAlpha=a;ctx.lineJoin=ctx.lineCap='round';ctx.stroke();ctx.globalAlpha=1;}
  function dot(p,col,r,sq){var c=P(p);ctx.fillStyle=col;ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.beginPath();
    if(sq)ctx.rect(c[0]-r,c[1]-r,2*r,2*r);else ctx.arc(c[0],c[1],r,0,6.2832);ctx.fill();ctx.stroke();}
  /* floor: 10 cm grid under the path, and the path's shadow on it */
  var z0=clip.lo[2]-3,g=10,x0=Math.floor(clip.lo[0]/g)*g,x1=Math.ceil(clip.hi[0]/g)*g,y0=Math.floor(clip.lo[1]/g)*g,y1=Math.ceil(clip.hi[1]/g)*g,x,y;
  for(x=x0;x<=x1+.1;x+=g)line([[x,y0,z0],[x,y1,z0]],'#111',1,.13);
  for(y=y0;y<=y1+.1;y+=g)line([[x0,y,z0],[x1,y,z0]],'#111',1,.13);
  var fl=function(p){return[p[0],p[1],z0]};
  line(clip.truth.slice(0,f+1).map(fl),'#111',2,.16);
  ctx.font='11px "iA Writer Mono S",ui-monospace,monospace';
  /* axes of the robot base frame at a corner of the floor: x forward, y to the robot's left, z up */
  var o=[x0,y0,z0],ax=[['x',[x0+g,y0,z0]],['y',[x0,y0+g,z0]],['z',[x0,y0,z0+g]]];
  ax.forEach(function(q){line([o,q[1]],'#111',1.6,.75);var e=P(q[1]),b0=P(o),dx=e[0]-b0[0],dy=e[1]-b0[1],n=Math.hypot(dx,dy)||1;
    ctx.fillStyle='#111';ctx.globalAlpha=.8;ctx.textAlign='center';ctx.fillText(q[0],e[0]+dx/n*8,e[1]+dy/n*8+4);ctx.globalAlpha=1;});
  /* true path: all of it faint, the part already played solid */
  line(clip.truth,'#111',1,.13);line(clip.truth.slice(0,f+1),'#111',1.8,1);
  /* prediction: one segment per second of video, each starting again from the recorded position */
  var pr=clip[v.key],c0=Math.floor(f/C)*C,c;
  for(c=0;c<c0;c+=C)line(pr.slice(c,c+C),v.col,2,.55);
  line(pr.slice(c0,f+1),v.col,2.8,1);
  var t=clip.truth[f],p=pr[f];
  line([fl(t),t],'#111',1,.25);line([t,p],v.col,1,.9);
  dot(t,'#111',4.2,false);dot(p,v.col,4,true);
  var e=Math.hypot(t[0]-p[0],t[1]-p[1],t[2]-p[2]);
  v.err.textContent='now '+e.toFixed(1)+' cm · clip mean '+clip[v.key+'_err'].toFixed(2)+' cm';
}
function tick(){
  if(clip){var f=Math.min(clip.frames-1,Math.max(0,Math.floor(video.currentTime*clip.fps+1e-3)));
    if(f!==frame||dirty){frame=f;dirty=false;views.forEach(function(v){draw(v,f)});
      fill.style.width=(100*(f+1)/clip.frames)+'%';count.textContent=(f/clip.fps).toFixed(1)+' / '+(clip.frames/clip.fps).toFixed(1)+' s';}}
  requestAnimationFrame(tick);
}
if(D.clips.length<2)tabs.style.display='none';
else D.clips.forEach(function(c,i){var b=document.createElement('button');b.type='button';b.textContent='Clip '+(i+1);b.onclick=function(){pick(i)};tabs.appendChild(b);});
playB.onclick=function(){wantPlay=!wantPlay;sync();};
function seek(ev){var r=bar.getBoundingClientRect(),u=Math.min(1,Math.max(0,(ev.clientX-r.left)/r.width));
  video.currentTime=Math.min(u*clip.frames/clip.fps,clip.frames/clip.fps-0.02);}
bar.addEventListener('pointerdown',function(ev){bar.setPointerCapture(ev.pointerId);video.pause();seek(ev);
  bar.onpointermove=seek;});
bar.addEventListener('pointerup',function(){bar.onpointermove=null;sync();});
views.forEach(function(v){var last=null;
  v.cv.addEventListener('pointerdown',function(ev){last=[ev.clientX,ev.clientY];v.cv.setPointerCapture(ev.pointerId);});
  v.cv.addEventListener('pointermove',function(ev){if(!last)return;yaw-=(ev.clientX-last[0])*0.01;
    pitch=Math.min(1.45,Math.max(0.05,pitch+(ev.clientY-last[1])*0.008));last=[ev.clientX,ev.clientY];dirty=true;});
  ['pointerup','pointercancel'].forEach(function(n){v.cv.addEventListener(n,function(){last=null;});});});
window.addEventListener('resize',function(){dirty=true;});
if('IntersectionObserver'in window)new IntersectionObserver(function(es){inView=es[0].isIntersecting;sync();},{threshold:.15}).observe(video);   /* the video, not the root: the root has no box in the compact grid layout */
else inView=true;
pick(0);requestAnimationFrame(tick);
})();
