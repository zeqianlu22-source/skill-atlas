export function particleField(canvas,toggle){
 const ctx=canvas?.getContext('2d');if(!ctx||!toggle||!window.matchMedia)return;
 const reduce=matchMedia('(prefers-reduced-motion: reduce)');
 let width=0,height=0,frame=0,visible=true,paused=reduce.matches,manual=false,points=[];
 toggle.hidden=false;
 function status(){toggle.textContent=paused?'开启动效':'暂停动效';toggle.setAttribute('aria-label',paused?'开启粒子动效':'暂停粒子动效');toggle.setAttribute('aria-pressed',String(paused));}
 function resize(){
  const rect=canvas.getBoundingClientRect(),scale=Math.min(devicePixelRatio||1,2);width=rect.width;height=rect.height;
  if(width<=0||height<=0)return;canvas.width=Math.round(width*scale);canvas.height=Math.round(height*scale);ctx.setTransform(scale,0,0,scale,0,0);
  points=Array.from({length:Math.min(44,Math.max(13,Math.round(width/13)))},()=>({x:Math.random()*width,y:Math.random()*height,dx:(Math.random()-.5)*.22,dy:(Math.random()-.5)*.22,r:.55+Math.random()*1.05}));
  draw();
 }
 function draw(){
  if(!width||!height)return;ctx.clearRect(0,0,width,height);
  for(let i=0;i<points.length;i++){
   const p=points[i];if(!paused){p.x=(p.x+p.dx+width)%width;p.y=(p.y+p.dy+height)%height;}
   ctx.fillStyle='rgba(180,255,223,.50)';ctx.beginPath();ctx.arc(p.x,p.y,p.r,0,Math.PI*2);ctx.fill();
   for(let j=i+1;j<points.length;j++){const q=points[j],distance=Math.hypot(p.x-q.x,p.y-q.y);if(distance>62)continue;ctx.strokeStyle='rgba(149,236,213,'+((1-distance/62)*.21)+')';ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();}
  }
 }
 function tick(){frame=0;draw();start();}
 function start(){if(!paused&&visible&&!document.hidden&&!frame)frame=requestAnimationFrame(tick);}
 function sync(){if(frame){cancelAnimationFrame(frame);frame=0;}status();start();}
 toggle.addEventListener('click',()=>{manual=true;paused=!paused;sync();});
 reduce.addEventListener('change',()=>{if(!manual){paused=reduce.matches;sync();}});
 document.addEventListener('visibilitychange',sync);
 if('IntersectionObserver' in window)new IntersectionObserver(entries=>{visible=entries[0]?.isIntersecting??true;sync();}).observe(canvas);
 if('ResizeObserver' in window)new ResizeObserver(resize).observe(canvas);else window.addEventListener('resize',resize);
 resize();sync();
}
