/* GRPOLab — UI controller. Wires the six modules to the GRPO engine. */
'use strict';
(function () {
const G = window.GRPO, C = window.Charts;
const $ = s => document.querySelector(s);
const el = (id) => document.getElementById(id);

/* ------------------------------ tab routing ------------------------------ */
const tabs = el('tabs');
tabs.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  [...tabs.children].forEach(x => x.classList.toggle('active', x === b));
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  el('view-' + b.dataset.view).classList.add('active');
  redrawActive();
});

/* ------------------------------ shared render ---------------------------- */
function opLabel(act) { return `${fmt(act.a)} ${act.sym.replace('r','')} ${fmt(act.b)} = ${fmt(act.result)}`; }
function fmt(x){ if (Math.abs(x-Math.round(x))<1e-6) return String(Math.round(x)); return x.toFixed(2); }

function renderPuzzle(box, puzzle){
  box.innerHTML = '';
  puzzle.nums.forEach((n,i)=>{
    if(i) { const a=document.createElement('span'); a.className='arrow'; a.textContent='·'; box.appendChild(a); }
    const c=document.createElement('span'); c.className='numchip'; c.textContent=fmt(n); box.appendChild(c);
  });
  const ar=document.createElement('span'); ar.className='arrow'; ar.textContent='→ target'; box.appendChild(ar);
  const t=document.createElement('span'); t.className='target'; t.textContent=fmt(puzzle.target); box.appendChild(t);
}

// compact textual path of a rollout: "6×5=30, 30−8=22"
function rollPath(roll){
  return roll.steps.map(s=>{
    const a=s.acts[s.chosen];
    return `${fmt(a.a)}${a.sym.replace('r','')}${fmt(a.b)}=${fmt(a.result)}`;
  }).join(', ') || '—';
}

function renderGroup(container, groupObj, rewardKey){
  container.innerHTML='';
  const {rolls, rewards, advs} = groupObj;
  // sort by reward desc for readability
  const order = rolls.map((_,i)=>i).sort((a,b)=>rewards[b]-rewards[a]);
  order.forEach(i=>{
    const roll=rolls[i], r=rewards[i], A=advs?advs[i]:null;
    const d=document.createElement('div');
    d.className='roll '+(roll.success?'win':'lose');
    let advPill='';
    if(A!==null){
      const cls = A>0.05?'pos':(A<-0.05?'neg':'zero');
      advPill=`<span class="pill ${cls}">A=${A>=0?'+':''}${A.toFixed(2)}</span>`;
    }
    d.innerHTML=`<div class="path">${rollPath(roll)}</div>
      <div class="rw"><span>${roll.success?'✓ solved':'✗ '+fmt(roll.finalVal)}</span>
      <span title="reward">r=${r.toFixed(2)}</span></div>
      ${advPill?`<div class="rw" style="border:0;padding-top:4px">${advPill}</div>`:''}`;
    container.appendChild(d);
  });
}

function renderTree(container, roll, target){
  container.innerHTML='';
  if(!roll.steps.length){ container.innerHTML='<div class="desc">No steps.</div>'; return; }
  roll.steps.forEach((s,si)=>{
    const div=document.createElement('div'); div.className='tstep';
    const state = s.nums.map(fmt).join(' , ');
    div.innerHTML=`<div class="st-head">step ${si+1} — state: [ ${state} ]</div>`;
    const bars=document.createElement('div'); bars.className='actbars';
    // show top actions by prob
    const idx=s.acts.map((_,i)=>i).sort((a,b)=>s.probs[b]-s.probs[a]).slice(0,6);
    idx.forEach(i=>{
      const a=s.acts[i], p=s.probs[i];
      const row=document.createElement('div');
      row.className='actbar'+(i===s.chosen?' chosen':'');
      row.innerHTML=`<span class="lab">${opLabel(a)}</span>
        <span class="track"><span class="fill" style="width:${(p*100).toFixed(1)}%"></span></span>
        <span class="val">${(p*100).toFixed(0)}%</span>`;
      bars.appendChild(row);
    });
    div.appendChild(bars);
    container.appendChild(div);
  });
  const fin=document.createElement('div');
  fin.className='note '+(roll.success?'':'warn');
  fin.innerHTML = roll.success
    ? `<b>✓ Solved.</b> Greedy rollout reaches the target ${fmt(target)}.`
    : `<b>Not solved.</b> Greedy rollout ends at ${fmt(roll.finalVal)} ≠ ${fmt(target)}. Train more.`;
  container.appendChild(fin);
}

/* animation loop registry so only the active view animates */
let raf=null, activeLoop=null;
function runLoop(fn){ stopLoop(); activeLoop=fn; const tick=()=>{ if(activeLoop!==fn) return; fn(); raf=requestAnimationFrame(tick); }; tick(); }
function stopLoop(){ activeLoop=null; if(raf) cancelAnimationFrame(raf); raf=null; }

/* =====================================================================
 * MODULE 1 — GRPO TRAINER
 * ===================================================================*/
const T = {
  trainer:null, running:false,
  hist:{succ:[],rew:[],ent:[],kl:[]},
};
function tCfg(){
  const mode = el('t-mode').value;
  const rand = G.rngFactory(0xC0FFEE);
  const fixed = mode==='single' ? G.makePuzzle(3, rand) : null;
  return {
    seed: 20260906, k:3,
    groupSize:+el('t-G').value, lr:+el('t-lr').value, beta:+el('t-beta').value,
    entropy:+el('t-ent').value, promptsPerStep: mode==='single'?2:4,
    rewardKey: el('t-reward').value, fixedPuzzle: fixed, baseline:'grpo',
  };
}
function tReset(){
  T.running=false; el('t-run').textContent='▶ Train';
  T.trainer=new G.GRPOTrainer(tCfg());
  T.hist={succ:[],rew:[],ent:[],kl:[]};
  tPushMetric({step:0,success:0,reward:0,entropy:Math.log(6),kl:0});
  tRender();
}
function tPushMetric(m){
  T.hist.succ.push(m.success); T.hist.rew.push(m.reward);
  T.hist.ent.push(m.entropy); T.hist.kl.push(m.kl);
  const cap=400; for(const k in T.hist) if(T.hist[k].length>cap) T.hist[k].shift();
}
function tStep(n){
  for(let i=0;i<n;i++){ const m=T.trainer.trainStep(); tPushMetric(m); }
}
function tRender(){
  const tr=T.trainer, h=T.hist;
  const last={ step:tr?tr.step:0, success:h.succ.at(-1)||0, reward:h.rew.at(-1)||0, entropy:h.ent.at(-1)||0 };
  el('t-s-step').textContent=last.step;
  el('t-s-succ').innerHTML=(last.success*100).toFixed(0)+'<small>%</small>';
  el('t-s-rew').textContent=last.reward.toFixed(2);
  el('t-s-ent').textContent=last.entropy.toFixed(2);
  // chart (normalize entropy & kl for shared 0..1-ish axis: use raw but auto-scale groups)
  const entMax=Math.log(8);
  C.lineChart(el('t-chart'), [
    {data:h.succ, color:'var(--good)', width:2.4},
    {data:h.rew, color:'var(--acc)'},
    {data:h.ent.map(v=>v/entMax), color:'var(--violet)', width:1.5},
    {data:h.kl.map(v=>Math.min(1,v/2)), color:'var(--warn)', width:1.5, dashed:true},
  ], {yMin:0, yMax:1.05, xLabel:'update step', cssH:250, fmtY:v=>v.toFixed(1)});
  // live group
  if(tr && tr.lastGroups.length){
    const g=tr.lastGroups[tr.lastGroups.length-1];
    renderPuzzle(el('t-puzzle'), g.puzzle);
    renderGroup(el('t-group'), g, tr.cfg.rewardKey);
  }
  // note about divergence
  const rk=tr?tr.cfg.rewardKey:'true';
  const note=el('t-note');
  if(rk!=='true' && last.step>8){
    const gap=(last.reward-last.success);
    note.className='note '+(gap>0.15?'bad':'warn');
    note.innerHTML=`Optimizing <b>${G.REWARDS[rk].name}</b>. Reward = <b>${last.reward.toFixed(2)}</b> but true success = <b>${(last.success*100).toFixed(0)}%</b>. Gap = <b>${gap>=0?'+':''}${gap.toFixed(2)}</b> — that gap is reward hacking.`;
  }
}
function tLoop(){ if(!T.running) return; tStep(1); tRender(); }
el('t-run').onclick=()=>{
  T.running=!T.running; el('t-run').textContent=T.running?'⏸ Pause':'▶ Train';
  if(T.running) runLoop(tLoop); else stopLoop();
};
el('t-step').onclick=()=>{ tStep(5); tRender(); };
el('t-reset').onclick=()=>{ stopLoop(); tReset(); };
['t-G','t-lr','t-beta','t-ent'].forEach(id=>{
  el(id).oninput=e=>{ el(id+'-v').textContent=(+e.target.value).toFixed(id==='t-G'?0:(id==='t-beta'||id==='t-ent'?3:2)); };
});
['t-G','t-lr','t-beta','t-ent'].forEach(id=> el(id).addEventListener('change', ()=>{
  // live-apply to running trainer where safe
  if(T.trainer){ T.trainer.cfg.groupSize=+el('t-G').value; T.trainer.cfg.lr=+el('t-lr').value;
    T.trainer.cfg.beta=+el('t-beta').value; T.trainer.cfg.entropy=+el('t-ent').value; }
}));
['t-reward','t-mode'].forEach(id=> el(id).addEventListener('change', ()=>{ stopLoop(); tReset(); }));

/* =====================================================================
 * MODULE 2 — COUNTDOWN ARENA
 * ===================================================================*/
const A = { puzzle:null, policy:new G.Policy() };
function aNew(){
  A.puzzle=G.makePuzzle(3, G.rngFactory((Math.random()*1e9)|0));
  A.policy=new G.Policy();
  renderPuzzle(el('a-puzzle'), A.puzzle);
  aRenderTree();
  el('a-note').innerHTML='A fresh (untrained) policy is nearly uniform over actions. Train it to concentrate probability on the solution path.';
}
function aRenderTree(){ renderTree(el('a-tree'), G.greedyRollout(A.policy, A.puzzle), A.puzzle.target); }
function aTrain(){
  const tr=new G.GRPOTrainer({seed:7, fixedPuzzle:A.puzzle, groupSize:14, lr:0.4, beta:0.01, entropy:0.01, promptsPerStep:2, rewardKey:'true'});
  let m; for(let i=0;i<160;i++) m=tr.trainStep();
  A.policy=tr.policy;
  aRenderTree();
  const gr=G.greedyRollout(A.policy, A.puzzle);
  el('a-note').innerHTML = gr.success
    ? `<b>✓ Trained.</b> After 160 GRPO updates the greedy policy solves it: <span class="kbd">${rollPath(gr)}</span>. Notice probability mass has collapsed onto the winning actions.`
    : `<b>Trained 160 steps.</b> This puzzle is stubborn — try a new one, or it may need more exploration (entropy).`;
}
el('a-new').onclick=aNew;
el('a-untrain').onclick=()=>{ A.policy=new G.Policy(); aRenderTree(); };
el('a-train').onclick=aTrain;
el('a-solve').onclick=()=>{
  const s=G.solve(A.puzzle);
  const box=el('a-tree');
  if(s.solvable){
    const path=s.path.map(a=>`${fmt(a.a)}${a.sym.replace('r','')}${fmt(a.b)}=${fmt(a.result)}`).join('  →  ');
    box.insertAdjacentHTML('afterbegin', `<div class="note"><b>A valid solution:</b> <span class="kbd">${path}</span></div>`);
  }
};

/* =====================================================================
 * MODULE 3 — GROUP ADVANTAGE EXPLORER
 * ===================================================================*/
const GP = { trainer:null };
function gpInit(){
  GP.trainer=new G.GRPOTrainer({seed:99, k:3, groupSize:+el('gp-G').value, lr:0.35, beta:0.01, entropy:0.01, promptsPerStep:1, rewardKey:el('gp-reward').value, fixedPuzzle:G.makePuzzle(3,G.rngFactory(77))});
  gpSample();
}
function gpSample(){
  const tr=GP.trainer;
  tr.cfg.groupSize=+el('gp-G').value; tr.cfg.rewardKey=el('gp-reward').value;
  // sample one group without updating: run trainStep with lr temporarily 0? simpler: build group manually
  const reward=G.REWARDS[tr.cfg.rewardKey];
  const puzzle=tr.cfg.fixedPuzzle;
  const rolls=[], rewards=[];
  for(let g=0;g<tr.cfg.groupSize;g++){ const r=G.rollout(tr.policy,puzzle,tr.rand); rolls.push(r); rewards.push(reward.fn(r,puzzle)); }
  const mu=G.mean(rewards), sd=G.std(rewards,mu);
  const advs=rewards.map(r=>(r-mu)/(sd+1e-4));
  renderPuzzle(el('gp-puzzle'), puzzle);
  renderGroup(el('gp-group'), {rolls,rewards,advs}, tr.cfg.rewardKey);
  el('gp-mean').textContent=mu.toFixed(2);
  el('gp-std').textContent=sd.toFixed(2);
  C.advBars(el('gp-bars'), advs, {cssH:160});
}
el('gp-G').oninput=e=>{ el('gp-G-v').textContent=e.target.value; };
el('gp-G').addEventListener('change', gpSample);
el('gp-reward').addEventListener('change', ()=>{ gpInit(); });
el('gp-sample').onclick=gpSample;
el('gp-reset').onclick=gpInit;
el('gp-train').onclick=()=>{ for(let i=0;i<20;i++) GP.trainer.trainStep(); gpSample(); };

/* =====================================================================
 * MODULE 4 — REWARD HACKING
 * ===================================================================*/
const H = { trainer:null, running:false, hist:{proxy:[],truev:[],gap:[]} };
function hCfg(){
  const mit=el('h-mit').value;
  const rewardKey = mit==='true' ? 'true' : el('h-reward').value;
  const beta = mit==='kl' ? 0.08 : 0.0;
  return {seed:2026, k:3, groupSize:14, lr:0.3, beta, entropy:0.008, promptsPerStep:4, rewardKey, fixedPuzzle:null, baseline:'grpo'};
}
function hReset(){
  H.running=false; el('h-run').textContent='▶ Optimize the proxy';
  H.trainer=new G.GRPOTrainer(hCfg());
  H.hist={proxy:[],truev:[],gap:[]};
  hRender();
}
function hStep(){
  const tr=H.trainer;
  const m=tr.trainStep();
  // measure TRUE success separately (m.success is already true-success), proxy = m.reward
  const proxy=m.reward, truev=m.success;
  H.hist.proxy.push(proxy); H.hist.truev.push(truev); H.hist.gap.push(proxy-truev);
  const cap=400; for(const k in H.hist) if(H.hist[k].length>cap) H.hist[k].shift();
}
function hRender(){
  const h=H.hist;
  const proxy=h.proxy.at(-1)||0, truev=h.truev.at(-1)||0, gap=proxy-truev;
  el('h-s-proxy').textContent=proxy.toFixed(2);
  el('h-s-true').innerHTML=(truev*100).toFixed(0)+'<small>%</small>';
  el('h-s-gap').textContent=(gap>=0?'+':'')+gap.toFixed(2);
  el('h-s-gap').style.color = gap>0.2?'var(--bad)':(gap>0.05?'var(--warn)':'var(--good)');
  C.lineChart(el('h-chart'), [
    {data:h.proxy, color:'var(--warn)', width:2.2},
    {data:h.truev, color:'var(--bad)', width:2.4},
    {data:h.gap, color:'var(--ink3)', width:1.5, dashed:true},
  ], {yMin:0, yMax:1.05, xLabel:'update step', cssH:250, fmtY:v=>v.toFixed(1)});
  if(H.trainer && H.trainer.lastGroups.length){
    const g=H.trainer.lastGroups[H.trainer.lastGroups.length-1];
    renderPuzzle(el('h-puzzle'), g.puzzle);
    renderGroup(el('h-group'), g, H.trainer.cfg.rewardKey);
  }
  const note=el('h-note'), mit=el('h-mit').value;
  if(H.trainer && H.trainer.step>10){
    if(mit==='true'){ note.className='note'; note.innerHTML=`<b>Mitigation: true verifier.</b> With an unhackable reward, proxy and true success move together — success = ${(truev*100).toFixed(0)}%. No gap to exploit.`; }
    else if(mit==='kl'){ note.className='note warn'; note.innerHTML=`<b>Mitigation: KL anchor (β=0.08).</b> Staying near the reference policy limits how far into the hack it can drift. Gap held to ${(gap).toFixed(2)}.`; }
    else { note.className='note bad'; note.innerHTML=`<b>Reward hacking in progress.</b> Proxy reward = ${proxy.toFixed(2)} while true success = ${(truev*100).toFixed(0)}%. The policy learned to game <b>${G.REWARDS[el('h-reward').value].name}</b>, not to solve the task.`; }
  }
}
function hLoop(){ if(!H.running) return; hStep(); hRender(); }
el('h-run').onclick=()=>{
  H.running=!H.running; el('h-run').textContent=H.running?'⏸ Pause':'▶ Optimize the proxy';
  if(H.running) runLoop(hLoop); else stopLoop();
};
el('h-reset').onclick=()=>{ stopLoop(); hReset(); };
['h-reward','h-mit'].forEach(id=> el(id).addEventListener('change', ()=>{ stopLoop(); hReset(); }));

/* =====================================================================
 * MODULE 5 — COMPARE
 * ===================================================================*/
const CM = { curves:null };
function cmRun(){
  const steps=+el('c-steps').value, Gn=+el('c-G').value;
  const seed=424242;
  function race(baseline){
    const tr=new G.GRPOTrainer({seed, k:3, groupSize:Gn, lr:0.3, beta:0.0, entropy:0.01, promptsPerStep:4, rewardKey:'true', baseline});
    const pts=[]; for(let i=0;i<steps;i++){ const m=tr.trainStep(); pts.push(m.success); }
    // smooth (EMA) for readability
    const ema=[]; let e=0; pts.forEach((v,i)=>{ e = i? 0.9*e+0.1*v : v; ema.push(e); });
    return {pts:ema, final:pts.slice(-10).reduce((a,b)=>a+b,0)/10};
  }
  const grpo=race('grpo'), ppo=race('ppo'), rf=race('reinforce');
  CM.curves={grpo,ppo,rf};
  el('c-final').innerHTML =
    `<span style="color:var(--acc)">GRPO ${(grpo.final*100).toFixed(0)}%</span> · `+
    `<span style="color:var(--warn)">PPO ${(ppo.final*100).toFixed(0)}%</span> · `+
    `<span style="color:var(--bad)">REINFORCE ${(rf.final*100).toFixed(0)}%</span>`;
  cmRender();
}
function cmRender(){
  if(!CM.curves){ return; }
  const {grpo,ppo,rf}=CM.curves;
  C.lineChart(el('c-chart'), [
    {data:grpo.pts, color:'var(--acc)', width:2.6},
    {data:ppo.pts, color:'var(--warn)', width:2},
    {data:rf.pts, color:'var(--bad)', width:2},
  ], {yMin:0, yMax:1.0, xLabel:'update step', cssH:300, fmtY:v=>(v*100).toFixed(0)+'%'});
}
el('c-steps').oninput=e=>el('c-steps-v').textContent=e.target.value;
el('c-G').oninput=e=>el('c-G-v').textContent=e.target.value;
el('c-run').onclick=cmRun;
el('c-cards').innerHTML=`
  <p><b style="color:var(--bad)">REINFORCE</b> — advantage = raw reward. No baseline → high-variance, slow, unstable.</p>
  <p><b style="color:var(--warn)">PPO</b> — advantage = reward − learned value V(s). A critic reduces variance but adds a whole second network to train.</p>
  <p><b style="color:var(--acc)">GRPO</b> — advantage = within-group standardized reward. Critic-free, low-variance for verifiable rewards. The 2026 default.</p>
  <p><b style="color:var(--violet)">DPO</b> — skips RL entirely: a closed-form loss on preference pairs (chosen ≻ rejected). Great for preferences, but needs paired data and no live verifier — orthogonal to RLVR.</p>`;

/* ------------------------------ init & resize ---------------------------- */
function redrawActive(){
  const v=document.querySelector('.tabs button.active').dataset.view;
  if(v==='trainer') tRender();
  else if(v==='arena'){ if(A.puzzle) aRenderTree(); }
  else if(v==='group'){ if(GP.trainer) gpSample(); }
  else if(v==='hack') hRender();
  else if(v==='compare') cmRender();
}
let rzT=null;
window.addEventListener('resize', ()=>{ clearTimeout(rzT); rzT=setTimeout(redrawActive,120); });

// boot
tReset();
aNew();
gpInit();
hReset();
})();
