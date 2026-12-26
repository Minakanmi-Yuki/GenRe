// Figure 1. One measured observation, nine sets of poses and mean AP across 19 detectors.
'use strict';
(() => {
  const scene = {...GENRE_TEASER,compact:true};
  const { Surface, orbit } = GenReView;
  const el = id => document.getElementById(id);
  const methods = ['Original','Specialist','Generalist'];
  const inks = ['#493e8c','#de8c69','#db9d65','#2176c5','#dce8f4'];
  const labels = ['#483e8c','#b65330','#156abd'];
  const outcomes = ['Strong FC','Marginal FC','Slip','Collision','Empty'];
  const colors = ['#0f766e','#34d399','#f59e0b','#dc2626','#64748b'];

  function swatch(color) {
    const chip = document.createElement('i');
    chip.style.setProperty('--color',color);
    return chip;
  }
  function legend(id,names,palette) {
    names.forEach((name,i) => {
      const label = document.createElement('span');
      label.append(swatch(palette[i]), name);
      el(id).append(label);
    });
  }
  legend('pose-key', outcomes, colors);
  const groups = scene.paradigms;
  legend('ap-key', groups.map(g=>g.name), inks);

  const grid = el('pose-grid');
  const views = [];
  methods.forEach((method,row) => {
    const label = document.createElement('div');
    label.className = row===2?'pose-row ours':'pose-row';
    label.style.color = labels[row];
    label.textContent = method;
    grid.append(label);
    for (const column of scene.columns) {
      const poses = column.rows[row];
      const fc = poses.filter(p=>p[0]<2).length;
      const cell = document.createElement('div');
      cell.className = 'pose-view' + (fc>=11?' good':fc<=7?' poor':'');
      const canvas = document.createElement('canvas');
      canvas.tabIndex = 0;
      canvas.setAttribute('aria-label',column.name+', '+method+'. '+fc+' of '+poses.length+
        ' grasps achieve force closure. Drag or use arrow keys to rotate all views.');
      const count = document.createElement('span');
      count.setAttribute('aria-hidden','true');
      count.textContent = fc+'/'+poses.length;
      cell.append(canvas,count);
      grid.append(cell);
      views.push({canvas,ctx:canvas.getContext('2d'),poses});
    }
  });
  for (const column of scene.columns) {
    const name = document.createElement('div');
    name.className = 'pose-name';
    name.textContent = column.name;
    grid.append(name);
  }

  const surface = new Surface(views[0].canvas,2.65);
  const palette = colors.map(hex=>hex.slice(1).match(/../g).map(channel=>parseInt(channel,16)));
  for (const view of views) {
    view.parts = view.poses.flatMap(p=>surface.gripper(p,palette[p[0]]));
  }
  const limits = views.flatMap(v=>v.poses.flatMap(p=>surface.outline(p)));
  const camera = orbit(views.map(v=>v.canvas), [0,83], (azimuth,elevation) => {
    surface.drawGrid(scene,views,limits,azimuth,elevation);
  }, {button:el('rank-spin'),arc:11,tilt:11,period:17000,fps:30});
  el('rank-reset').onclick = ()=>camera.reset();

  const chart = el('teaser-ap');
  const svg = chart.querySelector('svg');
  const tooltip = chart.querySelector('.ap-tooltip');
  function vector(parent,tag,attributes,content) {
    const node = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [k,v] of Object.entries(attributes))node.setAttribute(k,v);
    if (content!==undefined)node.textContent=content;
    parent.append(node);
    return node;
  }
  const signed = (v,places) => (v>0?'+':'−') + Math.abs(v).toFixed(places);
  function showValues(group,x) {
    const name=document.createElement('strong'), note=document.createElement('small');
    name.textContent=group.name+' · '+group.ap.toFixed(2)+' AP';
    note.textContent=group.note;
    tooltip.replaceChildren(name);
    if (group.delta) tooltip.append(signed(group.delta,2)+' AP vs. Original');
    tooltip.append(note);
    tooltip.hidden=false;
    tooltip.style.left=(x>chart.clientWidth/2 ? 0 : chart.clientWidth-tooltip.offsetWidth)+'px';
  }
  const hideValues=()=>tooltip.hidden=true;
  function drawChart() {
    const w=chart.clientWidth,h=chart.clientHeight;
    if(!w||!h)return;
    hideValues();
    svg.replaceChildren();
    svg.setAttribute('viewBox',[0,0,w,h].join(' '));
    const font=Math.min(13,Math.max(10.5,w/32));
    const left=font*2,base=h-8,top=18;
    const dx=(w-left-1)/groups.length;
    const y=value=>base-value*(base-top)/60;
    const tick={'font-size':font,'font-weight':500};
    for(let value=0;value<=60;value+=20){
      vector(svg,'line',{x1:left,x2:w,y1:y(value),y2:y(value),stroke:value?'#ccd7df':'#80919a',
        'stroke-width':1,'stroke-dasharray':value?'4 4':'none'});
      vector(svg,'text',{...tick,x:left-6,y:y(value)+font*.33,'text-anchor':'end'},value);
    }
    const sep=left+3*dx,baseline=y(groups[0].ap);
    vector(svg,'line',{x1:sep,x2:sep,y1:top-5,y2:base,stroke:'#a9b6c2','stroke-dasharray':'4 4','stroke-width':1.1});
    vector(svg,'line',{x1:left,x2:w,y1:baseline,y2:baseline,stroke:inks[0],'stroke-dasharray':'1 4','stroke-opacity':.8,'stroke-width':1.4});
    const textColors=['#493e8c','#b84b20','#a25817','#156abd','#485e7a'];
    groups.forEach((group,index)=>{
      const x=left+dx*(index+.5),value=group.ap;
      const description=group.name+' '+value.toFixed(2)+' AP. '+group.note+(group.delta?', '+signed(group.delta,2)+' AP vs. Original.':'.');
      const g=vector(svg,'g',{class:'ap-group',tabindex:0,role:'img','aria-label':description});
      g.style.setProperty('--delay',index*70+'ms');
      const bars=vector(g,'g',{class:'rise-bars'});
      vector(bars,'rect',{x:x-dx*.33,y:y(value),width:dx*.66,height:base-y(value),rx:1.4,fill:inks[index]});
      if(group.name==='Oracle'){
        vector(bars,'line',{x1:x-dx*.33,x2:x+dx*.33,y1:y(value),y2:y(value),stroke:'#6e88a3','stroke-width':2,'stroke-linecap':'butt'});
      }
      const delta=group.delta&&group.name!=='Oracle'?'('+signed(group.delta,1)+')':'';
      const stack=delta&&dx<font*6.4;
      const attrs={class:'reveal-value',x,fill:textColors[index],'font-size':font,'font-weight':index===3?730:550,
        'text-anchor':'middle',stroke:'white','stroke-width':3.6,'paint-order':'stroke'};
      vector(g,'text',{...attrs,y:y(value)-7-(stack?font+2:0)},value.toFixed(1)+(delta&&!stack?' '+delta:''));
      if(stack)vector(g,'text',{...attrs,y:y(value)-7,'font-size':font*.91},delta);
      vector(g,'rect',{class:'ap-hit',x:left+index*dx+1,y:1,width:dx-2,height:base-1});
      const show=()=>showValues(group,x);
      g.addEventListener('pointerenter',e=>{if(e.pointerType!=='touch')show()});
      g.addEventListener('pointercancel',hideValues);
      g.addEventListener('click',show);
      g.addEventListener('focus',show);
      g.addEventListener('pointerleave',e=>{if(e.pointerType!=='touch')hideValues()});
      g.addEventListener('blur',hideValues);
      g.addEventListener('keydown',e=>{if(e.key==='Escape')hideValues()});
    });
    revealChart(chart,'ap');
  }
  new ResizeObserver(drawChart).observe(chart);
  document.addEventListener('pointerdown',event=>{if(!chart.contains(event.target))hideValues()});
})();
