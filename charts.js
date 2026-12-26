// All main-text comparisons stay visible. Camera pairs keep the same order throughout.
'use strict';
(() => {
  const el=id=>document.getElementById(id);
  const data=RESULTS;
  const fixed=(v,n=2)=>v.toFixed(n);
  const signed=(v,n=1)=>(v>0?'+':'')+fixed(v,n);
  const formatName=name=>name.replace('Contact-GraspNet','Contact-<wbr>GraspNet')
    .replace('EconomicGrasp','Economic<wbr>Grasp').replace('VN-EdgeGrasp','VN-<wbr>EdgeGrasp')
    .replace('NeuGraspNet','Neu<wbr>GraspNet').replace('PointNetGPD','PointNet<wbr>GPD')
    .replace('ZeroGrasp','Zero<wbr>Grasp').replace('GraspNet','Grasp<wbr>Net');
  function pair([a,b],places=2,format=fixed) {
    return `<span class="values"><span>${format(a,places)}</span><span>${format(b,places)}</span></span>`;
  }
  function pairs(row,places) {
    return places.map((n,i)=>pair(row.slice(2*i,2*i+2),n));
  }
  function table(id,caption,headers,rows) {
    const container=el(id);
    const head=headers.map(label=>`<th scope="col">${formatName(label)}</th>`).join('');
    const body=rows.map(([name,values,style=''],i)=>{
      const type=style || (name==='GE-HGN'?'ours':name==='Oracle'?'oracle':'');
      const cells=values.map(v=>`<td>${v}</td>`).join('');
      return `<tr class="${type}" style="--delay:${i*28}ms"><th scope="row">${formatName(name)}</th>${cells}</tr>`;
    }).join('');
    container.innerHTML=`<table aria-label="${caption}"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
    if(container.querySelector('.grow-bar'))revealChart(container,id);
  }
  function meter(value,max,color='var(--green)') {
    return `<i class="meter" aria-hidden="true"><i class="grow-bar" style="width:${100*value/max}%;background:${color}"></i></i>`;
  }

  // Table 1 + Figure 8. Original and Oracle are reference rankings.
  table('estimators','GraspNet-1Billion AP and scoring cost for 200 grasps. RealSense then Kinect.',
    ['Estimator','Seen','Similar','Novel','Mean AP','Params','Time (ms)'],
    data.estimators.map(([name,...row])=>{
      const scores=pairs(row,[1,1,1,2]);
      const bars=meter(row[6],60,'var(--rs)')+meter(row[7],60,'var(--kn)');
      scores[3]=`<div class="ap-mean"><span class="twin">${bars}</span>${scores[3]}</div>`;
      const cost=row.length>8 ? [fixed(row[8])+'M',pair(row.slice(9))] : ['—','—'];
      return [name,[...scores,...cost]];
    }));

  // Table 2. Each bar shows the gain over this detector's own scores.
  table('detector-gains','AP after re-ranking and improvement over the detector. RealSense then Kinect.',
    ['Detector','Mean AP','Δ RealSense','Δ Kinect'],
    data.detectors.map(([name,...row])=>{
      const [apR,gainR,apK,gainK]=row.slice(12);
      const gain=(v,c)=>`<div class="gain">${meter(v,30,c)}<span>${signed(v)}</span></div>`;
      return [name,[pair([apR,apK],1),gain(gainR,'var(--rs)'),gain(gainK,'var(--kn)')]];
    }));
  // Figure 9. Each measurement has a separate baseline and unit.
  const runtimes=[
    ['Training · 80 epochs','PyTorch',1703,190,'h',9],
    ['AP evaluation · both cameras','graspnetAPI',626,7.4,'min',85]
  ];
  el('runtime').innerHTML=runtimes.map(([task,baseline,before,after,unit,speed])=>
    `<div class="timing">
      <div class="time-title"><span>${task}</span><strong>${speed}× faster</strong></div>
      <div><span>${baseline}</span>${meter(before,before,'#adbab9')}<span>${before.toLocaleString('en-US')} ${unit}</span></div>
      <div><span>GenRe</span>${meter(after,before)}<span>${after} ${unit}</span></div>
    </div>`).join('');
  revealChart(el('runtime'),'runtime');

  // Table 4 and Figure 4 use the same target detectors.
  const targets=data.advantage.map(([name])=>name);
  const margin=data.advantage.map(([,r,k])=>pair([r,k],1,signed));
  table('unseen','Zero-shot AP by held-out detector. RealSense then Kinect. Final row compares generalist to specialist.',
    ['Estimator',...targets],
    [...data.unseen.map(([name,...row])=>[name,pairs(row,[2,2,2,2,2,2])]),
      ['Δ vs. specialist',margin,'delta']]);
  table('cross-dataset','Zero-shot GraspClutter6D AP. RealSense then Kinect.',
    ['Estimator','Table','Bin','Shelf','Mean AP'],
    data.clutter.map(([name,...row])=>[name,pairs(row,[1,1,1,2])]));
  table('cross-camera','Zero-shot AP across sensors on 16 shared detectors.',
    ['Train → Test','Original','GE-HGN','Δ AP'],
    [['RealSense → Kinect',['21.80','28.44','+6.64']],['Kinect → RealSense',['24.14','32.27','+8.13']]]);

  // Figure 6. The same five colors label the 3D views and stacked bars.
  el('outcomes').innerHTML=data.outcomes.map(([name,...values],i)=>{
    values.push(100-values.reduce((a,b)=>a+b,0));
    const bars=values.map((v,j)=>`<span style="flex-basis:${v}%">${j<4?fixed(v,1):''}</span>`).join('');
    const alt=['strong force closure','marginal force closure','slip','collision','empty'].map((s,j)=>s+' '+fixed(values[j],1)+'%').join(', ');
    return `<div class="stack-row${name==='GE-HGN'?' ours':''}"><span>${formatName(name)}</span>
      <div role="img" aria-label="${name}, ${alt}" class="stack grow-bar" style="--delay:${i*44}ms">${bars}</div></div>`;
  }).join('');
  revealChart(el('outcomes'),'outcomes');

  // Table 3. Component ablations and neighborhood sizes share an AP scale.
  table('ablation','Module ablations. Mean AP on RealSense and Kinect and rotation rank flips.',
    ['Variant','Mean AP','Rank flips'],
    data.components.map(([name,r,k,flips])=>[name,[pair([r,k]),fixed(flips,1)+'%']]));
  table('graph','Surface graph configurations. RealSense then Kinect.',
    ['Layers','Neighbors','Params','Time (ms)','Mean AP'],
    data.graph.map(([layers,k,params,msR,msK,r,kn])=>
      [String(layers),[k,fixed(params)+'M',pair([msR,msK]),pair([r,kn])],layers===3&&k===8?'ours':'']));
  table('clearing','Real robot. Grasp success and scene completion in percent.',
    ['Ranking','EconomicGrasp','RNGNet','ZeroGrasp','Mean'],
    data.robot.map(([name,...row])=>[name,pairs(row,[1,1,1,1])]));
  table('failure-counts','Physical failures in all 81 trials. Empty grasps, slips during lift, drops in transit and safety aborts.',
    ['Ranking','Empty','Slip','Drop','Abort','Failures / attempts'],
    data.failures.map(([name,attempts,...counts])=>[name,[...counts,counts.reduce((a,b)=>a+b,0)+' / '+attempts]]));


  // Small multiples use native SVG paths, labeled axes and a shared series legend.
  function legend(labels,colors) {
    return '<div class="legend lines">'+labels.map((label,i)=>
      `<span style="--color:${colors[i]||'transparent'}" class="${colors[i]?'':'dashed'}">${label}</span>`).join('')+'</div>';
  }
  function plot(id,label,axis,series,colors,settings) {
    const {min,max,ticks,base,scaling}=settings;
    const W=236,H=131,L=25,R=222,T=9,B=108;
    const px=i=>L+(R-L)*i/(axis.length-1);
    const py=v=>B-(v-min)*(B-T)/(max-min);
    const text=(x,y,str,anchor='middle',color='#52655f')=>
      `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}">${str}</text>`;
    const path=(y,heavy=false)=>`<line x1="${L}" x2="${R}" y1="${y}" y2="${y}" stroke="${heavy?'#64736f':'#d4ddd9'}" ${heavy?'stroke-dasharray="4 4"':''}/>`;
    const grid=ticks.map(t=>path(py(t))+text(L-6,py(t)+4,t,'end')).join('');
    const axisLabels=axis.map((label,i)=>label===''?'':text(px(i),B+17,label)).join('');
    const clip=`<defs><clipPath id="clip-${id}"><rect class="draw-series" style="--duration:730ms" width="${W}" height="${H}"/></clipPath></defs>`;
    const graphs=series.map(([name,values],j)=>{
      const color=colors[j],weight=j===0?3:2;
      const coords=values.map((v,i)=>px(i)+','+py(v)).join(' ');
      const marks=values.map((v,i)=>{
        if(axis[i]==='' || (!scaling && j!==0 && i!==axis.length-1))return '';
        const x=px(i),y=py(v),t=i*715/(axis.length-1);
        return `<circle cx="${x}" cy="${y}" r="${j===0?3.55:2.7}" fill="${color}" stroke="#fff" class="show-point" style="--delay:${t}ms"><title>${name} · ${axis[i]} · ${fixed(v,scaling?1:2)}</title></circle>`;
      }).join('');
      const last=values.at(-1);
      const endLabel=scaling?`<g class="reveal-value" style="--delay:700ms">${text(R-1,py(last)-8,signed(last),'end',color)}</g>`:'';
      return `<g><polyline points="${coords}" stroke="${color}" stroke-width="${weight}" fill="none" clip-path="url(#clip-${id})"/>${marks}${endLabel}</g>`;
    }).reverse().join('');
    const alt=series.map(([name,values])=>name+' '+values.join(', ')).join('. ');
    return `<figure class="small-plot"><figcaption>${label}</figcaption>
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}. ${alt}">
        ${clip}${grid}${axisLabels}${base?path(py(base),true):''}${graphs}
      </svg></figure>`;
  }
  const poolNames=['GraspNet-1Billion','GraspClutter6D'],poolColors=['#0f766e','#c46642'];
  el('source-pool').innerHTML=legend(poolNames,poolColors)+'<div class="small-plots">'+
    data.scaling.map(([camera,axis,...rows],i)=>plot('pool-'+i,camera,axis,
      rows.map((v,j)=>[poolNames[j],v]),poolColors,{min:1,max:18,ticks:[4,8,12,16],scaling:true})).join('')+
    '</div><p class="axis-note">AP gain vs. number of training detectors</p>';
  revealChart(el('source-pool'),'pool');

  const colors=['#096e61','#6d509b','#58984c','#d07947','#428fc1'];
  const settings=[
    ['Fusion weight α',['0','','0.2','','0.4','','0.6','','0.8','','1']],
    ['Depth noise (mm)',[0,2,5,10]],
    ['Points retained (%)',[100,50,25,10]],
    ['Surface holes (%)',[0,20,40]]
  ];
  el('stress').innerHTML=legend([...data.sensitivity.map(row=>row[0]),'Original'],colors)+
    '<div class="small-plots">'+settings.map(([label,axis],j)=>
      plot('stress-'+j,label,axis,data.sensitivity.map(row=>[row[0],row[j+1]]),colors,
        {min:20,max:44,ticks:[20,28,36,44],base:28.04})).join('')+'</div>'+
    '<p class="axis-note">Mean AP across 19 RealSense detectors</p>';
  revealChart(el('stress'),'sensitivity');
})();
