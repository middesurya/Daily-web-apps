/* GRPO-Zero Lab — UI + live training driver */
(function(){
'use strict';
const G = window.GRPO;
const $ = id => document.getElementById(id);
const SYM = {PLUS:'+', MINUS:'−', TIMES:'×'};

// ---------------- state ----------------
let model=null, ref=null, opt=null;
let running=false, step=0, t0=0, elapsed=0;
let K=2;
const REF_REFRESH=20;
const hist = { rew:[], acc:[], kl:[], ent:[] };
let lastGreedyAcc=null;

function hp(){
  return {
    batch:+$('b').value|0, group:+$('g').value|0,
    temp:(+$('temp').value)/100,
    beta:(+$('beta').value)/1000,
    entcoef:(+$('ent').value)/1000,
    mu:+$('mu').value|0,
    clip:1.0, epsClip:0.2,
    constrained:$('constr').checked,
    lr:(+$('lr').value)*1e-5,
  };
}
function maxlenFor(k){ return 3*k+6; }

function build(){
  K = K||2;
  G.setK(K);
  const cfg={vocab:G.VOCAB.length, d:32, layers:2, maxlen:maxlenFor(K)};
  G.setSeed(1234 + K);
  model=new G.Model(cfg);
  ref=new G.Model(cfg); ref.cloneParamsFrom(model);
  opt=new G.Adam(model.params, hp().lr, 0.9, 0.99);
  step=0; elapsed=0; lastGreedyAcc=null;
  hist.rew=[]; hist.acc=[]; hist.kl=[]; hist.ent=[];
  syncTryInputs();
  drawAll(); updateStats(null); renderTryDefault();
  sampleViewer();
}
// render K number boxes and populate with a fresh solvable puzzle
function syncTryInputs(){
  G.setK(K);
  const p=G.samplePrompt();
  const box=$('numinputs'); box.innerHTML='';
  for(let i=0;i<K;i++){
    const inp=document.createElement('input');
    inp.className='numbox'; inp.id='n'+i; inp.value=p.nums[i];
    inp.addEventListener('keydown',e=>{ if(e.key==='Enter')solve(); });
    box.appendChild(inp);
  }
  $('tg').value=p.target;
}
function readNums(){
  const arr=[];
  for(let i=0;i<K;i++){ const el=document.getElementById('n'+i); let v=el?parseInt(el.value,10):NaN;
    if(!isFinite(v)) v=1+Math.floor(Math.random()*9); arr.push(Math.max(1,Math.min(9,v))); if(el)el.value=arr[i]; }
  return arr;
}

// ---------------- training ----------------
function doStep(){
  opt.lr = hp().lr;
  const h = hp();
  const ts=performance.now();
  const m = G.grpoStep(model, ref, opt, h);
  elapsed += performance.now()-ts;
  step++;
  if(step % REF_REFRESH === 0) ref.cloneParamsFrom(model); // trust-region refresh
  hist.rew.push(m.reward); hist.acc.push(m.exact); hist.kl.push(m.kl); hist.ent.push(m.ent);
  cap(hist.rew); cap(hist.acc); cap(hist.kl); cap(hist.ent);
  if(step % 8 === 0 || step===1){ lastGreedyAcc = G.evalAccuracy(model, 120, h.constrained); }
  updateStats(m);
  drawAll();
  sampleViewer();
}
function cap(a){ if(a.length>400) a.shift(); }

function loop(){
  if(!running) return;
  doStep();
  setTimeout(loop, 0);
}
function setRunning(on){
  running=on;
  const b=$('play');
  if(on){ if(!t0)t0=Date.now(); b.textContent='⏸ Pause'; b.classList.add('paused'); loop(); }
  else { b.textContent='▶ Train'; b.classList.remove('paused'); }
}

// ---------------- stats ----------------
function fmt(x,d){ return (x==null||!isFinite(x))?'—':x.toFixed(d==null?2:d); }
function updateStats(m){
  $('sStep').textContent = step;
  $('sTime').textContent = step? ((elapsed/Math.max(1,step)).toFixed(0)+' ms/step') : 'idle';
  $('sAcc').textContent = lastGreedyAcc==null?'—':(lastGreedyAcc*100).toFixed(0)+'%';
  $('sRew').textContent = m?fmt(m.reward):'—';
  $('sEnt').textContent = m?fmt(m.ent):'—';
  $('cRew').textContent = m?fmt(m.reward):'0.00';
  $('cAcc').textContent = m?((m.exact*100).toFixed(0)+'%'):'0%';
  $('cKl').textContent  = m?fmt(m.kl,3):'0.00';
  $('cEnt').textContent = m?fmt(m.ent):'0.00';
}

// ---------------- charts ----------------
function chart(canvasId, data, color, opts){
  opts=opts||{};
  const cv=$(canvasId); const dpr=window.devicePixelRatio||1;
  const w=cv.clientWidth||cv.parentNode.clientWidth-26, h=150;
  if(cv.width!==Math.floor(w*dpr)){ cv.width=Math.floor(w*dpr); cv.height=Math.floor(h*dpr); }
  const ctx=cv.getContext('2d'); ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  const pad={l:6,r:6,t:8,b:6};
  const x0=pad.l, x1=w-pad.r, y0=pad.t, y1=h-pad.b;
  let lo = opts.min!=null?opts.min:Math.min.apply(null,data.concat([0]));
  let hi = opts.max!=null?opts.max:Math.max.apply(null,data.concat([0.001]));
  if(opts.max==null){ hi=Math.max(hi, ...data); if(!isFinite(hi))hi=1; }
  if(hi-lo<1e-6) hi=lo+1e-6;
  // grid
  ctx.strokeStyle='#16203200'; ctx.lineWidth=1;
  ctx.strokeStyle='rgba(255,255,255,0.04)';
  for(let g=0;g<=3;g++){ const y=y0+(y1-y0)*g/3; ctx.beginPath();ctx.moveTo(x0,y);ctx.lineTo(x1,y);ctx.stroke(); }
  if(!data.length) return;
  const n=data.length;
  const X=i=> n<=1? x0 : x0+(x1-x0)*i/(n-1);
  const Y=v=> y1-(y1-y0)*( (Math.min(Math.max(v,lo),hi)-lo)/(hi-lo) );
  // area
  const grad=ctx.createLinearGradient(0,y0,0,y1);
  grad.addColorStop(0,color+'44'); grad.addColorStop(1,color+'02');
  ctx.beginPath(); ctx.moveTo(X(0),Y(data[0]));
  for(let i=1;i<n;i++) ctx.lineTo(X(i),Y(data[i]));
  ctx.lineTo(X(n-1),y1); ctx.lineTo(X(0),y1); ctx.closePath(); ctx.fillStyle=grad; ctx.fill();
  // line
  ctx.beginPath(); ctx.moveTo(X(0),Y(data[0]));
  for(let i=1;i<n;i++) ctx.lineTo(X(i),Y(data[i]));
  ctx.strokeStyle=color; ctx.lineWidth=1.8; ctx.lineJoin='round'; ctx.stroke();
  // last dot
  ctx.beginPath(); ctx.arc(X(n-1),Y(data[n-1]),2.6,0,7); ctx.fillStyle=color; ctx.fill();
}
function drawAll(){
  chart('chRew', hist.rew, '#35e0d0', {min:0,max:1});
  chart('chAcc', hist.acc, '#4ade80', {min:0,max:1});
  chart('chKl',  hist.kl,  '#f472b6', {min:0});
  chart('chEnt', hist.ent, '#fbbf24', {min:0});
}

// ---------------- rollout viewer ----------------
function exprString(nums, chosen){
  const L=G.ansLen(); let parts=[]; let ok=true;
  for(let k=0;k<L;k++){ const name=G.VOCAB[chosen[k]];
    if(k%2===0){ const si=G.SLOTTOK.indexOf(name); if(si<0||si>=nums.length){ok=false; parts.push('?');} else parts.push(String(nums[si])); }
    else parts.push(SYM[name]||'?'); }
  return parts.join(' ');
}
function sampleViewer(){
  if(!model) return;
  const constrained=$('constr').checked;
  const p=G.samplePrompt(); const pIds=G.promptTokens(p);
  const Gn=Math.min(+$('g').value|0, 10);
  const comps=[];
  for(let i=0;i<Gn;i++){ const s=G.sampleCompletion(model,pIds,(+$('temp').value)/100,constrained,false);
    const rw=G.reward(p,s.ansIds); comps.push({chosen:s.chosen, rw}); }
  const rs=comps.map(c=>c.rw.r);
  const mean=rs.reduce((a,x)=>a+x,0)/rs.length;
  let vv=0; for(const x of rs) vv+=(x-mean)*(x-mean); vv/=rs.length; const std=Math.sqrt(vv)+1e-4;
  // header
  $('rohead').innerHTML =
    `<span class="pill">numbers <b>[ ${p.nums.join(', ')} ]</b></span>`+
    `<span class="pill">target <span class="t">${p.target}</span></span>`+
    `<span class="pill">group mean r <b>${mean.toFixed(2)}</b> · std ${std.toFixed(2)}</span>`+
    `<span class="pill">G = <b>${Gn}</b></span>`;
  // rows sorted by reward desc
  comps.sort((a,b)=>b.rw.r-a.rw.r);
  const grp=$('grp'); grp.innerHTML='';
  for(const c of comps){
    const adv=(c.rw.r-mean)/std;
    const val=c.rw.value;
    const exact=c.rw.exact;
    const col = adv>0.02? '#4ade80' : (adv<-0.02? '#fb6f6f' : '#5e738f');
    const div=document.createElement('div');
    div.className='row'+(exact?' ok':'');
    div.style.borderLeftColor=col;
    const valstr = (val==null)?'<span style="color:#fb6f6f">invalid</span>':('= '+val);
    div.innerHTML =
      `<span class="tick">${exact?'✅':(c.rw.value==null?'⛔':'·')}</span>`+
      `<span class="expr">${exprString(p.nums,c.chosen)} <span class="eq">${valstr}</span></span>`+
      `<span class="rw">r ${c.rw.r.toFixed(2)}</span>`+
      `<span class="adv" style="color:${col}">A ${adv>=0?'+':''}${adv.toFixed(2)}</span>`;
    grp.appendChild(div);
  }
}

// ---------------- try it ----------------
function renderTryDefault(){ $('tryout').className='tryout'; $('tryout').textContent='Greedy-decode the current policy on your own puzzle. Numbers 1–9; the policy picks an order + operators.'; }
function tryConfigForK(){
  // ensure the try-it uses K inputs; we keep 3 inputs but only first K used when K<3; for K=4 add note.
}
function solve(){
  if(!model){ return; }
  G.setK(K);
  const arr=readNums();
  const target=Math.max(0,Math.min(99,(parseInt($('tg').value,10)||0)));
  $('tg').value=target;
  const p={nums:arr, target};
  const pIds=G.promptTokens(p);
  const s=G.sampleCompletion(model,pIds,1.0,$('constr').checked,true); // greedy
  const rw=G.reward(p,s.ansIds);
  const out=$('tryout');
  const es=exprString(arr,s.chosen);
  if(rw.exact){ out.className='tryout ok'; out.innerHTML=`policy: <b>${es} = ${rw.value}</b> &nbsp;✅ solved  (target ${target})`; }
  else if(rw.value==null){ out.className='tryout no'; out.innerHTML=`policy emitted an invalid arrangement (a slot reused). target ${target}.`; }
  else { out.className='tryout no'; out.innerHTML=`policy: <b>${es} = ${rw.value}</b> &nbsp;✗ target was ${target} (off by ${Math.abs(rw.value-target)})`; }
}
function rnd(){
  G.setK(K); const p=G.samplePrompt();
  for(let i=0;i<K;i++){ const el=document.getElementById('n'+i); if(el)el.value=p.nums[i]; }
  $('tg').value=p.target;
  solve();
}

// ---------------- wiring ----------------
function bindSlider(id, valId, fmt){ const el=$(id); const upd=()=>{ $(valId).textContent=fmt(+el.value); }; el.addEventListener('input',upd); upd(); }
function initUI(){
  bindSlider('lr','vLr', v=>(v*1e-5).toExponential(1).replace('e','e'));
  bindSlider('g','vG', v=>String(v));
  bindSlider('b','vB', v=>String(v));
  bindSlider('beta','vBeta', v=>(v/1000).toFixed(3));
  bindSlider('temp','vT', v=>(v/100).toFixed(2));
  bindSlider('ent','vEnt', v=>(v/1000).toFixed(3));
  bindSlider('mu','vMu', v=>String(v));

  // difficulty segmented control
  $('segK').addEventListener('click', e=>{
    const btn=e.target.closest('button'); if(!btn) return;
    [...$('segK').children].forEach(b=>b.classList.remove('on')); btn.classList.add('on');
    K=+btn.dataset.k; setRunning(false); t0=0; build();
  });

  $('play').addEventListener('click',()=> setRunning(!running));
  $('step').addEventListener('click',()=>{ if(running)setRunning(false); doStep(); });
  $('reset').addEventListener('click',()=>{ setRunning(false); t0=0; build(); });
  $('constr').addEventListener('change',()=>{ setRunning(false); build(); });
  $('solve').addEventListener('click', solve);
  $('rnd').addEventListener('click', rnd);
  $('tg').addEventListener('keydown',e=>{ if(e.key==='Enter')solve(); });

  window.addEventListener('resize', drawAll);
  build();
}
if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',initUI); else initUI();
})();
