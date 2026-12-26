'use strict';
(() => {
  const $ = q => document.querySelector(q);
  const $$ = q => Array.from(document.querySelectorAll(q));
  const menu=$('#menu-links'),toggle=$('.menu-btn');
  function openMenu(on) {
    menu.classList.toggle('open',on);
    toggle.setAttribute('aria-expanded',String(on));
    toggle.querySelector('use').setAttribute('href',on?'#x':'#menu');
  }
  toggle.addEventListener('click',()=>openMenu(!menu.classList.contains('open')));
  document.addEventListener('click',e=>{if(menu.classList.contains('open')&&!e.composedPath().includes(toggle))openMenu(false)});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&menu.classList.contains('open')){openMenu(false);toggle.focus()}});
  const links=$$('nav a'), sections=links.map(a=>$(a.hash)), header=$('.site-header');
  let tick=0, current=null;
  function scroll() {
    tick=0;
    const distance=document.documentElement.scrollHeight-innerHeight;
    header.style.setProperty('--progress',Math.min(1,Math.max(0,scrollY/(distance||1))));
    header.classList.toggle('scrolled',scrollY>12);
    const index=scrollY>=distance-3?sections.length-1:sections.findLastIndex(s=>s.getBoundingClientRect().top<Math.min(210,innerHeight*.3));
    if(index!==current) {
      links.forEach((a,i)=>i===index?a.setAttribute('aria-current','location'):a.removeAttribute('aria-current'));
      current=index;
    }
  }
  function queueScroll(){if(!tick)tick=requestAnimationFrame(scroll)}
  window.addEventListener('scroll',queueScroll,{passive:true});
  new ResizeObserver(queueScroll).observe(document.body);

  // The main method illustration is the only paper plate.
  const box=$('#lightbox'), area=$('.zoom-area');
  $('#open-method').onclick=$('.enlarge').onclick=()=>{
    area.classList.remove('expanded');$('#magnify').textContent='Zoom in';
    box.showModal();area.scrollTo(0,0);
  };
  function zoom() {
    const on=area.classList.toggle('expanded');
    $('#magnify').textContent=on?'Fit to screen':'Zoom in';
    area.scrollTo(0,0);
  }
  $('#magnify').onclick=zoom;
  $('.zoom-area img').onclick=zoom;
  $$('dialog').forEach(d=>{
    d.querySelector('[data-close]').onclick=()=>d.close();
    d.addEventListener('click',e=>{if(e.target===d)d.close()});
  });

  // Keep the single demo playable with native controls, even without JavaScript.
  const video=$('#film');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const saveData=navigator.connection?.saveData;
  let inView=false, userPaused=false;
  function syncDemo() {
    if(!inView || document.hidden) {
      video.pause();
    } else if(!userPaused && !reduced.matches && !saveData && video.paused) {
      video.play().catch(()=>{}); // Native controls remain available if autoplay is blocked.
    }
  }
  video.addEventListener('play',()=>{
    userPaused=false;
  });
  video.addEventListener('pause',()=>{
    if(inView && !document.hidden && !video.ended)userPaused=true;
  });
  if(!saveData && !reduced.matches){
    const warm=new IntersectionObserver(entries=>{
      if(!entries.some(e=>e.isIntersecting))return;
      warm.disconnect();
      video.preload='auto';
    },{rootMargin:'180px 0px 480px'});
    warm.observe(video);
  }
  new IntersectionObserver(entries=>{
    const entry=entries.at(-1);
    if(entry.isIntersecting && entry.intersectionRatio<0.12)return;
    inView=entry.isIntersecting;
    syncDemo();
  },{threshold:[0,0.12]}).observe(video);
  document.addEventListener('visibilitychange',syncDemo);

  const copy=$('#copy-citation'),bib=$('#bibtex');
  let timer;
  copy.onclick=async()=>{
    let ok=false;
    try{await navigator.clipboard.writeText(bib.textContent.trim());ok=true}
    catch {
      const range=document.createRange();range.selectNodeContents(bib);
      const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);
      try{ok=document.execCommand('copy')}catch{}
      if(ok)sel.removeAllRanges();
    }
    copy.querySelector('span').textContent=ok?'Copied':'Select and copy';
    clearTimeout(timer);timer=setTimeout(()=>copy.querySelector('span').textContent='Copy BibTeX',2200);
  };
})();
