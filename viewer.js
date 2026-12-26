// Load the recorded geometry near each figure, including when opened from disk.
'use strict';
function loadPointClouds(container,source,render,fallback) {
  const observer=new IntersectionObserver(entries=>{
    if(!entries.some(e=>e.isIntersecting))return;
    observer.disconnect();
    const script=document.createElement('script');
    script.src=source;
    script.onload=render;
    script.onerror=()=>{container.textContent=fallback};
    document.head.append(script);
  },{rootMargin:'760px 0px'});
  observer.observe(container);
}

// Figure 7. Each column shares an observation and a camera across both rankings.
(() => {
  const grid=document.getElementById('rollouts');
  const splits=['Seen','Similar','Novel'];
  const names=['GraspGen','RGBMatters','Contact-GraspNet'];
  const methods=['Original','GE-HGN'];
  const palette=['#0f766e','#34d399','#f59e0b','#dc2626','#64748b'];
  const outcomes=['Strong FC','Marginal FC','Slip','Collision','Empty'];
  document.getElementById('outcome-key').innerHTML=outcomes.map((name,i)=>
    `<span style="--color:${palette[i]}">${name}</span>`).join('');
  const colors=palette.map(hex=>hex.slice(1).match(/../g).map(c=>parseInt(c,16)));
  // Reserve all six cells before fetching the points to keep the page stable.
  const cells=splits.map(()=>[]);
  methods.forEach((method,r)=>{
    const label=document.createElement('div');
    label.className='pose-row';
    label.textContent=method;
    grid.append(label);
    splits.forEach((split,c)=>{
      const cell=document.createElement('div');
      cell.className='pose-view '+(r?'good':'poor');
      const canvas=document.createElement('canvas');
      const score=document.createElement('span');
      score.setAttribute('aria-hidden','true');
      cell.append(canvas,score);
      grid.append(cell);
      cells[c].push({canvas,score});
    });
  });
  splits.forEach(split=>{
    const label=document.createElement('div');
    label.textContent=split;
    label.className='pose-name';
    grid.append(label);
  });

  function start() {
    GENRE_CASES.forEach((scene,c)=>{
      scene.compact=true;
      const surface=new GenReView.Surface(cells[c][0].canvas,2.2);
      const views=cells[c].map(({canvas,score},r)=>{
        const poses=scene.rows[r];
        const fc=poses.filter(p=>p[0]<2).length;
        score.textContent=fc+'/'+poses.length;
        canvas.tabIndex=0;
        canvas.setAttribute('aria-label',`${splits[c]} objects, ${names[c]}, ${methods[r]}. ${fc} of 12 grasps achieve force closure. Drag or use arrow keys to rotate both views. Space pauses motion. Home resets the view.`);
        const parts=poses.flatMap(p=>surface.gripper(p,colors[p[0]]));
        return {canvas,ctx:canvas.getContext('2d'),parts};
      });
      const bounds=scene.rows.flatMap(row=>row.flatMap(p=>surface.outline(p)));
      GenReView.orbit(views.map(v=>v.canvas),[0,83],(yaw,pitch)=>{
        surface.drawGrid(scene,views,bounds,yaw,pitch);
      },{arc:12,tilt:11,period:17000,fps:24});
    });
  }
  loadPointClouds(grid,'assets/cases.js',start,
    'Force closure in the top 12 increased from 4 (Seen), 5 (Similar) and 1 (Novel) to 12 in each scene.');
})();

// Figure 11. Each cloud and grasp come from the same physical attempt.
(() => {
  const strip=document.querySelector('.failure-views');
  loadPointClouds(strip,'assets/failures.js',()=>{
    for(const canvas of strip.querySelectorAll('canvas')) {
      const scene=GENRE_FAILURES[canvas.dataset.object];
      const surface=new GenReView.Surface(canvas,2.2);
      const parts=surface.gripper(scene.pose,[192,53,47],3.5);
      const views=[{canvas,ctx:surface.ctx,parts}];
      const bounds=surface.outline(scene.pose);
      canvas.tabIndex=0;
      canvas.setAttribute('aria-label',canvas.getAttribute('aria-label')+
        '. Drag or use arrow keys to rotate. Space toggles rotation. Home resets the view.');
      GenReView.orbit([canvas],scene.view,(yaw,pitch)=>{
        surface.drawGrid(scene,views,bounds,yaw,pitch);
      },{arc:19,tilt:4,period:17000,fps:22});
    }
  },'The gripper closed empty on the cup, tin, star fruit and plush toy. The corn slipped during lifting and the strawberry fell in transit.');
})();
