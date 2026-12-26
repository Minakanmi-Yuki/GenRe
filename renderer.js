// Project XYZ/RGB samples from the observation or the annotated target.
// A depth buffer resolves the point cloud and gripper in the same frame.
'use strict';
const GenReView = (() => {
  const rad = Math.PI/180;
  const clamp = (v,lo,hi) => Math.max(lo,Math.min(hi,v));
  const plus = (p,dir,k) => p.map((v,j)=>v+k*dir[j]);
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const rgba = (r,g,b) => r | (g<<8) | (b<<16) | 0xff000000;
  const memory = new WeakMap();
  function unpack(scene) {
    if (memory.has(scene)) return memory.get(scene);
    const stream = Uint8Array.from(atob(scene.points),c=>c.charCodeAt(0));
    const dv = new DataView(stream.buffer);
    const n = stream.length/9, points = new Float32Array(n*3), colors = new Uint32Array(n);
    for(let i=0; i<n; ++i) {
      for(let a=0;a<3;a++) points[i*3+a]=dv.getInt16(i*9+a*2,true)/4;
      let r=stream[i*9+6],g=stream[i*9+7],b=stream[i*9+8];
      if(scene.compact) {
        const l=(.3*r+.5*g+.2*b)*.15+38;
        r=Math.round(.69*r+l);g=Math.round(.69*g+l);b=Math.round(.69*b+l);
      } else if(scene.muteColor) {
        const l=(.30*r+.55*g+.15*b)*.54;
        r=Math.round(.46*r+l);g=Math.round(.46*g+l);b=Math.round(.46*b+l);
      }
      colors[i]=rgba(r,g,b);
    }
    const data={n,points,colors};
    memory.set(scene,data);
    return data;
  }
  function basis(yaw,pitch) {
    const a=yaw*rad,b=pitch*rad,c=Math.cos(a),s=Math.sin(a),p=Math.sin(b),q=Math.cos(b);
    return [[c,s,0],[-s*p,c*p,q],[s*q,-c*q,p]];
  }
  // One camera for each group. Autonomous motion, pointer drags and keyboard input
  // all use the same angles. Resuming never snaps back to a preset orientation.
  function orbit(canvases, start, paint, {button, arc=23, tilt=0, period=16000, fps=30}={}) {
    const reduced=matchMedia('(prefers-reduced-motion: reduce)');
    const visible=new Set(), held=new Set();
    let rot=start.slice(), phase=0, prev=0, raf=0, timer=0;
    let enabled=!reduced.matches, idleAt=0, dirty=true;
    const modal=canvases[0].closest('dialog');
    function awake() {
      return visible.size && !document.hidden && (document.querySelector('dialog[open]')===modal);
    }
    function schedule() {
      if(!raf && awake())raf=requestAnimationFrame(frame);
    }
    function refresh() { dirty=true; schedule() }
    function frame(now) {
      raf=0;
      if(!awake()) {prev=0;return}
      if(enabled && !held.size && now>=idleAt) {
        if(!prev)prev=now;
        const elapsed=now-prev;
        if(elapsed>=1000/fps-1.5){
          const next=phase+Math.PI*2*Math.min(elapsed,80)/period;
          const step=Math.sin(next)-Math.sin(phase);
          rot[0]+=arc*step;
          rot[1]=clamp(rot[1]+tilt*step,5,165);
          phase=next%(2*Math.PI);
          prev=now;
          dirty=true;
        }
        schedule();
      } else {
        prev=0;
        clearTimeout(timer);
        if(enabled && !held.size)timer=setTimeout(schedule,Math.ceil(idleAt-now));
      }
      if(dirty){paint(...rot);dirty=false}
    }
    function sleep() {
      clearTimeout(timer);cancelAnimationFrame(raf);
      prev=raf=timer=0;
    }
    function wake() {
      if(!awake())sleep();
      else refresh();
    }
    function setMotion(on) {
      enabled=on;idleAt=0;prev=0;
      if(button) {
        button.title=on?'Pause rotation':'Start rotation';
        button.setAttribute('aria-label',button.title);
        button.querySelector('use').setAttribute('href',on?'#pause':'#play');
      }
      if(!on)sleep();
      refresh();
    }
    function interact() {
      phase=prev=0;
      idleAt=performance.now()+2400;
      refresh();
    }
    function reset({immediate=false}={}) {
      rot=start.slice();interact();
      if(immediate)idleAt=0;
    }
    function move(dx,dy) {
      rot[0]+=dx;
      rot[1]=clamp(rot[1]+dy,5,165);
      interact();
    }
    const observer=new IntersectionObserver(entries=>{
      for(const entry of entries){
        if(entry.isIntersecting)visible.add(entry.target);
        else visible.delete(entry.target);
      }
      wake();
    });
    const resize=new ResizeObserver(refresh);
    for(const canvas of canvases) {
      let last=null;
      canvas.addEventListener('pointerdown',e=>{
        if(!e.isPrimary||e.button!==0||last)return;
        last={x:e.clientX,y:e.clientY,id:e.pointerId};
        held.add(canvas);
        canvas.setPointerCapture(e.pointerId);canvas.classList.add('dragging');
        interact();
      });
      canvas.addEventListener('pointermove',e=>{
        if(last?.id!==e.pointerId)return;
        move((e.clientX-last.x)*.43,(e.clientY-last.y)*.32);
        last.x=e.clientX;last.y=e.clientY;
      });
      canvas.addEventListener('lostpointercapture',e=>{
        if(last?.id!==e.pointerId)return;
        last=null;held.delete(canvas);
        canvas.classList.remove('dragging');interact();
      });
      canvas.addEventListener('keydown',e=>{
        const delta={ArrowLeft:[-6,0],ArrowRight:[6,0],ArrowDown:[0,6],ArrowUp:[0,-6]}[e.key];
        if(Array.isArray(delta)) {e.preventDefault();move(...delta)}
        if(!button && e.key===' '){e.preventDefault();if(!e.repeat)setMotion(!enabled)}
        if(e.key==='Home'){e.preventDefault();reset()}
      });
      resize.observe(canvas);observer.observe(canvas);
    }
    const dialogs=new MutationObserver(wake);
    document.querySelectorAll('dialog').forEach(d=>dialogs.observe(d,{attributes:true,attributeFilter:['open']}));
    document.addEventListener('visibilitychange',wake);
    reduced.addEventListener('change',e=>setMotion(!e.matches));
    if(button)button.onclick=()=>setMotion(!enabled);
    setMotion(enabled);
    return {refresh,reset};
  }
  class Surface {
    constructor(canvas,renderRatio) {
      this.renderRatio=renderRatio;
      this.canvas=canvas; this.ctx=canvas.getContext('2d');
    }
    resize() {
      const canvas=this.canvas, ratio=this.renderRatio??clamp(window.devicePixelRatio,1.8,2.25);
      const w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio);
      if (!w || !h) return false;
      if(w!==this.w||h!==this.h) {
        canvas.width=this.w=w;canvas.height=this.h=h;
        this.image=this.ctx.createImageData(w,h);
        this.pixels=new Uint32Array(this.image.data.buffer);
        this.depth=new Float32Array(w*h);
      }
      this.ratio=ratio;
      return true;
    }
    project(p) {
      return [this.cx+dot(p,this.view[0])*this.scale,this.cy-dot(p,this.view[1])*this.scale,dot(p,this.view[2])];
    }
    // Keep repeated views pixel-aligned. Only the gripper overlays need to differ.
    copyTo(canvas,ctx) {
      if(canvas.width!==this.w)canvas.width=this.w;
      if(canvas.height!==this.h)canvas.height=this.h;
      ctx.putImageData(this.image,0,0);
    }
    paint(scene,yaw,pitch,isHero=false,bounds=null) {
      if(!this.resize())return false;
      const {w,h,pixels,depth}=this;
      const {n,points,colors}=unpack(scene);
      this.view=basis(yaw,pitch);
      const [X,Y,Z]=this.view;
      let scale;
      this.cx=w*.5;this.cy=h*.5;
      if(isHero||bounds) {
        // Fit the current projection, including the wrist, above the controls.
        let left=Infinity,right=-Infinity,low=Infinity,high=-Infinity;
        function include(x,y,z) {
          const u=X[0]*x+X[1]*y, v=Y[0]*x+Y[1]*y+Y[2]*z;
          left=Math.min(left,u);right=Math.max(right,u);low=Math.min(low,v);high=Math.max(high,v);
        }
        for(let j=0;j<points.length;j+=12)include(points[j],points[j+1],points[j+2]);
        if(bounds){
          // One common projection includes the tips of every displayed pose.
          for(const p of bounds)include(...p);
          // Leave some room for the lower-right count when the aspect ratio allows it.
          const pad=scene.compact ? Math.min(12*this.ratio,h*.063) : 14*this.ratio;
          scale=Math.min((w-pad)/(right-left+9),(h-pad)/(high-low+9));
          const offset=scene.compact?Math.min(.056*w,(w-(right-left)*scale-pad)*.5):0;
          this.cx=w*.5-offset-(left+right)*scale*.5;
          this.cy=h*.5+(low+high)*scale*.5;
        } else {
          for(const step of [0,-49,-73]){
            for(const s of [-1,1])include(...plus(plus(scene.center,scene.axes[0],step),scene.axes[1],s*(step===-73?8:scene.width/2+8)));
          }
          scale=Math.min((w-46*this.ratio)/(right-left+12),(h-62*this.ratio)/(high-low+8),w/335);
          this.cx=w*.49-(left+right)*scale*.5;
          this.cy=h*.5-8*this.ratio+(low+high)*scale*.5;
        }
      } else {
        const e=scene.extent;
        scale=Math.min(w/(2*e[0]+58),h/(2*e[1]+78));
      }
      this.scale=scale;
      pixels.fill(0);depth.fill(-10000);
      const r0=Math.max(1.14,scale*(scene.radius ?? (isHero ? .91 : bounds ? 1.28 : 1.52)));
      for(let i=0,j=0;i<n;++i,j+=3){
        const x=points[j],y=points[j+1],z=points[j+2];
        const sx=this.cx+scale*(X[0]*x+X[1]*y);
        const sy=this.cy-scale*(Y[0]*x+Y[1]*y+Y[2]*z);
        const sz=Z[0]*x+Z[1]*y+Z[2]*z;
        const r=r0*(.86+((i*31)%13)*.023);
        const x0=Math.max(0,Math.ceil(sx-r)),x1=Math.min(w-1,Math.floor(sx+r));
        const y0=Math.max(0,Math.ceil(sy-r)),y1=Math.min(h-1,Math.floor(sy+r));
        for(let a=y0;a<=y1;++a) {
          let ix=a*w+x0;
          const rr=r*r-(a-sy)*(a-sy);
          for(let b=x0;b<=x1;++b,++ix) {
            if(depth[ix]<sz && (b-sx)*(b-sx)<=rr) {depth[ix]=sz;pixels[ix]=colors[i]}
          }
        }
      }
      if (isHero) this.jaw(scene);
      if(!bounds)this.ctx.putImageData(this.image,0,0);
      return true;
    }
    triangle(a,b,c,color) {
      const {w,h,pixels,depth}=this;
      const m=b[0]-a[0],n=b[1]-a[1],p=c[0]-a[0],q=c[1]-a[1],det=m*q-n*p;
      if (Math.abs(det)<.01) return;
      const x0=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))),x1=Math.min(w-1,Math.ceil(Math.max(a[0],b[0],c[0])));
      const y0=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))),y1=Math.min(h-1,Math.ceil(Math.max(a[1],b[1],c[1])));
      for(let y=y0;y<=y1;y++) for(let x=x0;x<=x1;x++) {
        const s=((x-a[0])*q-(y-a[1])*p)/det,t=((y-a[1])*m-(x-a[0])*n)/det;
        if(s<-.001 ||t<-.001 ||s+t>1.001)continue;
        const z=a[2]+s*(b[2]-a[2])+t*(c[2]-a[2]), idx=y*w+x;
        if(z>depth[idx]) {pixels[idx]=color;depth[idx]=z}
      }
    }
    block(axes,p,sizes,base) {
        for(let i=0;i<3;i++) {
          const j=(i+1)%3,k=(i+2)%3;
          const sign=dot(axes[i],this.view[2])>0?1:-1;
          const normal=axes[i].map(x=>x*sign);
          const l=clamp(.77+.31*dot(normal,this.view[1])-.19*dot(normal,this.view[0])+.21*dot(normal,this.view[2]),.53,1.25);
          const color=rgba(...base.map(c=>clamp(Math.round(c*l+(l-1)*76),0,255)));
          const pos=plus(p,axes[i],sign*sizes[i]*.5);
          const [a,b,c,d]=[[-1,-1],[-1,1],[1,1],[1,-1]].map(([u,v])=>this.project(plus(plus(pos,axes[j],u*sizes[j]*.5),axes[k],v*sizes[k]*.5)));
          this.triangle(a,b,c,color);this.triangle(c,d,a,color);
        }
    }
    jaw({axes,center,width}) {
      const [A,B]=axes;
      const block=(...args)=>this.block(axes,...args);
      const orange=[247,92,25],dark=[36,62,78],t=8;
      block(plus(center,A,-45),[t,width+2*t,t],orange);
      for(const s of [-1,1]) {
        const side=plus(center,B,s*(width+t)/2);
        block(plus(side,A,-20.5),[41,t,t],orange);
        block(plus(side,A,-1.5),[4,t+.4,t+.4],[185,57,12]);
      }
      block(plus(center,A,-58),[18,11,11],orange);
      block(plus(center,A,-68),[5,14,14],dark);
    }
    // Use the same outline both for fitting the camera and for drawing the pose.
    outline([,width,tip,A,B,depth=15]) {
      const stem=plus(tip,A,-(depth+24)), half=width/2;
      return [plus(tip,B,-half),plus(stem,B,-half),plus(stem,B,half),plus(tip,B,half),stem,plus(stem,A,-21)];
    }
    // Reuse the observation and z-buffer across the cells for a scene. Restore both
    // before drawing the next set so poses from one ranking never occlude another.
    drawGrid(scene,views,limits,yaw,pitch) {
      if(!this.paint(scene,yaw,pitch,false,limits))return;
      if(views.length>1) {
        const size=this.depth.length;
        if(this.baseDepth?.length!==size){
          this.baseDepth=new Float32Array(size);
          this.baseColors=new Uint32Array(size);
        }
        this.baseDepth.set(this.depth);
        this.baseColors.set(this.pixels);
      }
      for(const [i,{canvas,ctx,parts}] of views.entries()) {
        if(i>0) {
          this.depth.set(this.baseDepth);
          this.pixels.set(this.baseColors);
        }
        for(const part of parts)this.block(...part);
        this.copyTo(canvas,ctx);
      }
    }
    // The pose, opening and insertion depth come from the detector. A constant
    // display thickness keeps fingers visible in the smaller cells.
    gripper([,width,tip,A,B,depth],color,t=5) {
      const C=A.map((_,i)=>A[(i+1)%3]*B[(i+2)%3]-A[(i+2)%3]*B[(i+1)%3]);
      const axes=[A,B,C],length=depth+24,stem=plus(tip,A,-length);
      const finger=sign=>[axes,plus(plus(tip,A,-length/2),B,sign*(width+t)/2),[length,t,t],color];
      return [finger(-1),finger(1),[axes,stem,[t,width+2*t,t],color],
              [axes,plus(stem,A,-10),[20,t,t],color]];
    }
    overlay(poses,ctx=this.ctx) {
      ctx.save();ctx.lineCap='round';ctx.lineJoin='round';
      [...poses].reverse().forEach((pose,idx)=>{
        const type=pose[0],path=this.outline(pose);
        ctx.beginPath();
        path.forEach((p,i)=>{
          const [x,y]=this.project(p); if(i===0||i===4)ctx.moveTo(x,y);else ctx.lineTo(x,y);
        });
        const weight=(idx===poses.length-1?3:2.25)*this.ratio*clamp(this.w/890,.66,1.05);
        ctx.lineWidth=weight+this.ratio*1.4;ctx.strokeStyle='#ffffffde';ctx.stroke();
        ctx.lineWidth=weight;ctx.strokeStyle=outcomeColors[type];ctx.stroke();
      });
      ctx.restore();
    }
  }
  const outcomeColors=['#027364','#22ba90','#df8900','#e53b27','#687998'];
  return {Surface,orbit,clamp,plus,outcomeColors};
})();
