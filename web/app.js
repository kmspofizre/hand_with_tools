'use strict';

const $ = id => document.getElementById(id);
const display = $('frame'), screenBox = $('viewport'), seek = $('seek');
const tools = { PH1: 'Отвёртка PH1', HEX: 'Отвёртка HEX 2,5', FR1: 'Захват FR1' };
const fmt = (v, n=1) => Number.isFinite(v) ? v.toFixed(n).replace('.', ',') : '—';
const pad = n => String(n).padStart(2, '0');
const clock = t => pad(Math.floor(t/60)) + ':' + pad(Math.floor(t%60));
let state, frameURL, drag, scrubbing=false, dirty=true, online=false;
let controlsBusy=false, lastActivity=0, frameFailure=0, lastStages='';
const pending=[];

function indicators(id, labels) {
  return labels.map(key => {
    const cell = document.createElement('span');
    cell.dataset.key = key;
    cell.textContent = '—';
    $(id).append(cell);
    return cell;
  });
}
const jointCells = indicators('joints', ['J1','J2','J3','J4','J5','J6']);
const xyz = indicators('tcp', ['X','Y','Z']);

function progress(t, d) {
  seek.max = d || 1;
  seek.value = t;
  seek.style.setProperty('--progress', (d ? t/d*100 : 0) + '%');
  $('time').textContent = clock(t);
  seek.setAttribute('aria-valuetext', clock(t) + ' / ' + clock(d));
}

function showStages(s) {
  const box = $('stages');
  const signature = JSON.stringify([s.stages,s.duration,s.handover_s]);
  if (lastStages !== signature) {
    lastStages=signature;
    box.replaceChildren();
    $('markers').replaceChildren();
    s.stages.forEach((stage, i) => {
      const row = document.createElement('button');
      row.textContent = stage.name;
      row.dataset.index = pad(i+1);
      row.title = clock(stage.start);
      row.onclick = () => command('seek',stage.start);
      box.append(row);
      if (stage.start > 0 && s.duration) {
        const tick = document.createElement('span');
        tick.style.left = (100*stage.start/s.duration)+'%';
        $('markers').append(tick);
      }
    });
    if (s.handover_s!=null) {
      const marker=document.createElement('span');
      marker.className='swap-marker';
      marker.style.left=(100*s.handover_s/s.duration)+'%';
      $('markers').append(marker);
    }
  }
  $('num').textContent = pad(s.stage+1)+' / '+pad(s.stages.length);
  const active = box.children[s.stage];
  if (!active || active.hasAttribute('aria-current')) return;
  box.querySelector('[aria-current]')?.removeAttribute('aria-current');
  active.setAttribute('aria-current','step');
  const a=active.getBoundingClientRect(), b=box.getBoundingClientRect();
  if (a.bottom>b.bottom || a.top<b.top) box.scrollTop += a.top-b.top-(b.height-a.height)/2;
}

function showDemo(s) {
  const demo=!!s.single_dock, waiting=!!s.awaiting_swap;
  const combo=demo && s.trial==='combo';
  const title=demo?'Один док':'Смена насадок';
  if ($('project').textContent!==title) {
    $('project').textContent=title;
    document.title='SO-101 · '+title;
    $('docks').textContent=demo?'Док':'Доки';
  }
  $('contactTest').hidden=demo;
  $('demoGuide').hidden=!demo;
  $('handover').hidden=!waiting;
  $('toggle').disabled=waiting;
  $('toggle').title=waiting?'Сначала подтвердите замену':'Запуск или пауза · Пробел';
  $('inspect').hidden=s.trial==='plan' || (demo && (!combo || waiting));
  $('inspect').textContent=combo?'К замене':s.trial==='lift' || s.passed?'К переносу':'К остановке';
  $('inspect').title=combo?'Перейти к ручной замене в доке':'Показать перенос или последнюю операцию';
  if (!demo) return;
  $('phase').textContent=combo && !s.post_swap?'FR1 → PH1':'PH1';
  $('demoText').textContent=!combo
    ? 'PH1 в доке, решётка на опорах. Рука ставит два винта с полки и возвращает отвёртку.'
    : waiting
      ? 'Рука вернула FR1 и отошла от дока. После подтверждения запись продолжится с PH1.'
      : s.post_swap
        ? 'Замена подтверждена. Рука ставит два винта с полки и возвращает PH1 в док.'
        : 'Рука переносит решётку с лотка на опоры и возвращает FR1. В '+clock(s.handover_s)+' запись остановится для ручной замены.';
}

function render(s) {
  if (!state || s.trial!==state.trial || s.view!==state.view || s.time!==state.time || s.playing!==state.playing) dirty=true;
  state=s;
  online=true;
  $('link').textContent = 'MuJoCo';
  $('link').className = 'online';
  $('ros').className = s.ros ? 'online' : '';
  $('ros').title = s.ros ? 'ROS 2 подключён' : 'ROS 2 не подключён';
  if (!state.trials) return;
  const label=JSON.stringify(s.trials);
  if ($('trial').dataset.key!==label) {
    $('trial').replaceChildren(...Object.entries(s.trials).map(([v,k]) => new Option(k,v)));
    $('trial').dataset.key=label;
  }
  $('trial').value=s.trial;
  $('verdict').textContent=s.note;
  $('verdict').className=s.passed===false?'warn':s.passed?'ok':'';
  $('mode').textContent=s.view==='inventory'?(s.single_dock ? 'Полный комплект E · допечатка для этого сценария — '+(s.trial==='combo'?'12':'7')+' деталей' : 'Печать · 68 STL / 108 деталей'):s.trial==='plan'?'Только кинематика':s.source==='reference'?'Эталонная запись MuJoCo':'Локальный расчёт MuJoCo';
  $('moment').textContent=s.torque===null?'—':fmt(s.torque,2)+' Н·м';
  $('moment').className=s.torque>=0.981?'warn':'';
  showDemo(s);
  $('toggle').setAttribute('aria-label',s.awaiting_swap ? 'Ожидание замены' : s.playing ? 'Пауза' : 'Запуск');
  $('playIcon').setAttribute('d',s.playing ? 'M6 5h4v14H6zM14 5h4v14h-4z' : 'M7 4v16l13-8z');
  $('tool').textContent = tools[s.tool] || 'Без насадки';
  $('end').textContent = clock(s.duration);
  if (!scrubbing || s.awaiting_swap) progress(s.time,s.duration);
  for (const btn of $('views').children) btn.setAttribute('aria-pressed', btn.dataset.view===s.view);
  for (const btn of $('rates').children) btn.setAttribute('aria-pressed', +btn.dataset.rate===s.speed);
  showStages(s);
  xyz.forEach((c,i) => c.textContent=fmt(s.tcp?.[i]));
  jointCells.forEach((c,i) => c.textContent=fmt(s.joints?.[i]));
  $('lift').textContent = fmt(s.contact?.lift_mm,2)+' мм';
  $('open').textContent = fmt(s.contact?.open_mm,2)+' мм';
}

function offline() {
  online=false;
  dirty=true;
  $('link').className='error';
  $('link').textContent='Нет связи';
  $('ros').className='';
  $('loading').textContent='Восстанавливаем соединение…';
  $('loading').hidden=false;
}

async function request(path, options={}) {
  const res = await fetch(path,{cache:'no-store',signal:AbortSignal.timeout(12000),...options});
  if (!res.ok) throw Error(path+' '+res.status);
  return res;
}

// One control request at a time. A long drag must never queue hundreds of
// stale poses. Keep discrete commands ordered, merge adjacent camera events.
function command(action,value) {
  if (!online) return;
  const item = action==='orbit' ? {action,...value} : {action,value};
  const tail = pending.at(-1);
  if (tail?.action===action && action==='orbit') {
    tail.dx+=item.dx;
    tail.dy+=item.dy;
  } else if (tail?.action===action && action==='zoom') tail.value*=value;
  else if (tail?.action===action && ['seek','view','speed'].includes(action)) tail.value=value;
  else pending.push(item);
  service();
}

async function service() {
  if (controlsBusy) return;
  controlsBusy=true;
  try {
    do {
      const item=pending.shift();
      const res = item ? await request('/command',{
        method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(item)
      }) : await request('/state');
      render(await res.json());
      if (item) dirty=true;
    } while (pending.length);
  } catch (error) {
    pending.length=0;
    offline();
  } finally {
    lastActivity=Date.now();
    controlsBusy=false;
  }
}
setInterval(() => { if (!document.hidden && Date.now()-lastActivity>240) service(); },100);

// Decode before replacing the image. Never issue concurrent frame requests.
async function updateFrame() {
  if (!document.hidden && online && (dirty || state?.playing || drag)) {
    dirty=false;
    const began=performance.now();
    let next;
    try {
      const res=await request('/frame.jpg?ts='+Date.now());
      next=URL.createObjectURL(await res.blob());
      const buffer=new Image();
      buffer.src=next;
      await buffer.decode();
      display.src=next;
      if (frameURL) URL.revokeObjectURL(frameURL);
      frameURL=next;
      display.hidden=false;
      $('loading').hidden=online;
      frameFailure=0;
    } catch (err) {
      if (next) URL.revokeObjectURL(next);
      dirty=true;
      if (++frameFailure>1) {
        $('loading').textContent='Ожидаем кадр MuJoCo…';
        $('loading').hidden=false;
      }
    }
    setTimeout(updateFrame,frameFailure ? 800 : Math.max(0,40-(performance.now()-began)));
  } else setTimeout(updateFrame,45);
}

function step(direction) {
  if (!state) return;
  const n=Math.max(0,Math.min(state.stage+direction,state.stages.length-1));
  command('seek',state.stages[n].start);
}
$('trial').onchange=event=>command('trial',event.target.value);
$('confirmSwap').onclick=()=>{
  if (!state?.awaiting_swap) return;
  if (state.view==='docks') command('view','overview');
  command('confirm_swap');
};
$('inspect').onclick=()=>{
  if (!state) return;
  command('pause');
  if (state.handover_s!=null) {
    command('view','docks');
    command('seek',state.handover_s);
    return;
  }
  if (['nominal','resistance'].includes(state.trial) && state.passed) {
    const stage = state.stages.find(step=>step.name==='Перенос А → Б');
    command('view','work');
    command('seek',stage?.start || 0);
    command('play');
    return;
  }
  command('view',state.trial==='lift'?'work':'detail');
  command('seek',Math.max(0,state.trial==='lift'?state.duration*.39:state.duration-(state.trial==='fork'?8:2.5)));
  command('play');
};
$('toggle').onclick=() => command(state?.playing ? 'pause' : 'play');
$('prev').onclick=() => step(-1);
$('next').onclick=() => step(1);
$('reset').onclick=() => command('reset');
$('home').onclick=() => command('view',state?.view || 'overview');
for (const btn of $('views').children) btn.onclick=() => command('view',btn.dataset.view);
for (const btn of $('rates').children) btn.onclick=() => command('speed',+btn.dataset.rate);
seek.oninput=() => {
  scrubbing=true;
  progress(+seek.value,+seek.max);
  command('seek',+seek.value);
};
seek.onchange=seek.onblur=seek.onpointercancel=() => {scrubbing=false;};
document.addEventListener('keydown', e => {
  if (e.target.closest('button,input,select') || e.altKey || e.ctrlKey || e.metaKey || e.repeat) return;
  if (e.code==='Space') {e.preventDefault(); $('toggle').click();}
  if (e.code==='ArrowRight') step(1);
  if (e.code==='ArrowLeft') step(-1);
});

screenBox.onpointerdown=e => {
  if (e.button!==0 || !e.isPrimary) return;
  screenBox.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,id:e.pointerId};
};
screenBox.onpointermove=e => {
  if (!drag || drag.id!==e.pointerId) return;
  const scale=180/screenBox.clientWidth;
  command('orbit',{dx:(e.clientX-drag.x)*scale,dy:(e.clientY-drag.y)*scale});
  drag.x=e.clientX;
  drag.y=e.clientY;
};
screenBox.onlostpointercapture=() => {drag=null;};
screenBox.addEventListener('wheel',e => {
  e.preventDefault();
  const amount=e.deltaY*(e.deltaMode===1 ? 16 : 1);
  command('zoom',Math.exp(Math.max(-.25,Math.min(.25,amount*.0013))));
},{passive:false});
screenBox.ondblclick=$('home').onclick;
$('full').hidden=!document.fullscreenEnabled;
$('full').onclick=() => document.fullscreenElement ? document.exitFullscreen() : document.querySelector('.sim').requestFullscreen();
document.addEventListener('visibilitychange',() => {
  if (!document.hidden) {dirty=true; service();}
});
service();
updateFrame();
