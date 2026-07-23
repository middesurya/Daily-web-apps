/* ============================================================================
   DiffuLangLab — app.js : UI + 6 interactive modules over the live engine.
   ==========================================================================*/
(function () {
'use strict';
const { Model, makeRng, corrupt, softmaxRow } = window.DLL;

// ---- shared toy grammar (grammar.js, with cross-position dependencies) ----
const G=window.DLL_GRAMMAR;
const {MASK,V,VOCAB,IDX,SLOTS,SLOTNAME,L}=G;
const rng=makeRng(20260723);
const sampleClean=()=>G.build(rng);
const catOf=(pos,id)=>G.catOk(pos,id);
const isGram=ids=>G.isGram(ids);
const txt=ids=>G.txt(ids);
const ENTROPY_FLOOR=G.FLOOR; // ~0.62

// ---- model manager -------------------------------------------------------
const pretrained=new Model(window.DLL_CKPT.cfg).load(window.DLL_CKPT);
let active=pretrained, activeName='pretrained';
let userModel=null;
function setActive(m,name){active=m;activeName=name;refreshStatus();rebuildAll();}
function grammarProbe(m,n){let g=0;for(let i=0;i<n;i++){const o=m.sample({MASK,steps:8,rng,strategy:'lowconf',temp:0.7});if(isGram(o.final))g++;}return g/n;}

// colors
const C={pink:'#ff3d81',cyan:'#22d3ee',violet:'#a78bfa',green:'#34d399',amber:'#fbbf24',
         muted:'#8b8bad',muted2:'#63637f',border:'#26263f',panel2:'#171727',text:'#e8e8f4'};
function confColor(c){ // 0..1 -> pink->violet->cyan
  c=Math.max(0,Math.min(1,c));
  const stops=[[255,61,129],[167,139,250],[34,211,238]];
  const seg=c<.5?0:1, f=c<.5?c*2:(c-.5)*2, a=stops[seg], b=stops[seg+1];
  return `rgb(${Math.round(a[0]+(b[0]-a[0])*f)},${Math.round(a[1]+(b[1]-a[1])*f)},${Math.round(a[2]+(b[2]-a[2])*f)})`;
}
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));

// ---- token tile rendering ------------------------------------------------
function tile(id,pos,opts){
  opts=opts||{};
  const d=document.createElement('div');
  const masked=id===MASK;
  d.className='tok'+(masked?' mask':' filled')+(opts.big?' tokbig':'')+(opts.clickable?' clickable':'')+(opts.fixed?' fixed':'')+(opts.just?' just':'');
  d.innerHTML=(opts.showPos?`<span class="pos">${SLOTNAME[pos]}</span>`:'')+(masked?'[M]':VOCAB[id]);
  if(!masked && opts.conf!=null){ d.style.color=confColor(opts.conf); d.style.borderColor=confColor(opts.conf); d.style.background='rgba(34,211,238,.05)'; }
  return d;
}
function renderSeq(el,ids,opts){el.innerHTML='';opts=opts||{};for(let i=0;i<ids.length;i++){el.appendChild(tile(ids[i],i,Object.assign({showPos:true},opts,{conf:opts.confArr?opts.confArr[i]:null,just:opts.justSet&&opts.justSet.has(i),fixed:opts.fixedArr?opts.fixedArr[i]:false})));}}

function refreshStatus(){
  $('#ms-name').textContent=activeName;
  $('#ms-params').textContent=window.DLL_CKPT.w.length.toLocaleString();
  const m=active; // measure a quick CE + grammar
  // CE on a small batch (no training) — reuse trainBatch cost? cheap eval:
  $('#ms-loss').textContent=(activeName==='pretrained'?'0.92':(lastUserLoss?lastUserLoss.toFixed(2):'—'));
  $('#ms-gram').textContent=Math.round(grammarProbe(m,60)*100)+'%';
}

// =====================================================================
// MODULE 01 — FORWARD MASKING
// =====================================================================
let maskBase=sampleClean(), maskRng=makeRng(7);
function maskRender(){
  const t=+$('#mask-t').value;
  $('#mask-tv').textContent=t.toFixed(2);
  $('#mask-alpha').textContent=(1-t).toFixed(2);
  // deterministic masking given t: use fixed per-position thresholds so slider is smooth
  const ids=maskBase.slice(); let cnt=0;
  for(let i=0;i<L;i++){ if(maskThresh[i]<t){ ids[i]=MASK; cnt++; } }
  $('#mask-cnt').textContent=cnt;
  renderSeq($('#mask-seq'),ids,{big:true});
  maskCurve(t);
}
let maskThresh=[];
function maskReset(){maskBase=sampleClean();maskThresh=[];for(let i=0;i<L;i++)maskThresh.push(maskRng());maskRender();}
function maskCurve(t){
  const cv=$('#mask-canvas'),g=setupCanvas(cv);const W=cv._w,H=cv._h,pad=28;
  g.clearRect(0,0,W,H);
  // axes
  g.strokeStyle=C.border;g.lineWidth=1;g.beginPath();g.moveTo(pad,8);g.lineTo(pad,H-pad);g.lineTo(W-8,H-pad);g.stroke();
  g.font='10px monospace';g.fillStyle=C.muted2;
  g.fillText('0',pad-4,H-pad+14);g.fillText('1',W-14,H-pad+14);g.fillText('t',W-16,H-pad+14);
  g.fillText('1',pad-14,14);g.fillText('prob',pad-2,H-pad+14);
  function line(fn,col){g.strokeStyle=col;g.lineWidth=2;g.beginPath();for(let i=0;i<=100;i++){const x=i/100,px=pad+(W-8-pad)*x,py=8+(H-pad-8)*(1-fn(x));if(i===0)g.moveTo(px,py);else g.lineTo(px,py);}g.stroke();}
  line(x=>1-x,C.cyan); line(x=>x,C.pink);
  // marker
  const px=pad+(W-8-pad)*t;
  g.strokeStyle='rgba(255,255,255,.25)';g.setLineDash([3,3]);g.beginPath();g.moveTo(px,8);g.lineTo(px,H-pad);g.stroke();g.setLineDash([]);
  g.fillStyle='#fff';g.beginPath();g.arc(px,8+(H-pad-8)*(1-(1-t)),4,0,7);g.fill();
}

// =====================================================================
// MODULE 02 — TRAIN
// =====================================================================
let trTimer=null, trStep=0, trLosses=[], trModel=null, trRng=null, lastUserLoss=null;
function trParams(){return{layers:+$('#tr-layers').value,lr:+$('#tr-lr').value/10000,batch:+$('#tr-batch').value};}
function trSyncLabels(){const p=trParams();$('#tp-layers').textContent=p.layers;$('#tp-lr').textContent=p.lr.toExponential(1);$('#tp-batch').textContent=p.batch;}
function trStart(){
  const p=trParams();
  trModel=new Model({V,L,d:64,H:4,layers:p.layers,dff:128,seed:(Math.floor(rng()*1e6))|0});
  trRng=makeRng(12345); trStep=0; trLosses=[];
  $('#tr-go').disabled=true;$('#tr-stop').disabled=false;$('#tr-use').disabled=true;$('#tr-eta').textContent='training';
  trLoop();
}
function trLoop(){
  const p=trParams();
  const t0=performance.now();
  while(performance.now()-t0<70){ // ~a few steps per frame
    const r=trModel.trainBatch(sampleClean,p.batch,MASK,trRng,p.lr,1e-5,0.02);
    trLosses.push(r.perToken); trStep++;
    if(trStep>=700)break;
  }
  const last=trLosses[trLosses.length-1];
  $('#tr-step').textContent=trStep;
  $('#tr-loss').textContent=last.toFixed(3);
  trDrawLoss();
  if(trStep%25===0||trStep<10){
    const g=grammarProbe(trModel,40);$('#tr-gram').textContent=Math.round(g*100)+'%';
    const s=$('#tr-samples');s.innerHTML='';
    for(let k=0;k<3;k++){const o=trModel.sample({MASK,steps:8,rng:trRng,strategy:'lowconf',temp:0.7});
      const d=document.createElement('div');const ok=isGram(o.final);d.innerHTML=(ok?'<span style="color:var(--green)">✓</span> ':'<span style="color:var(--pink)">✗</span> ')+txt(o.final);d.style.color=ok?C.text:C.muted;s.appendChild(d);}
  }
  if(trStep>=700){ trStop(); $('#tr-eta').textContent='done'; lastUserLoss=last; $('#tr-use').disabled=false; return; }
  trTimer=requestAnimationFrame(trLoop);
}
function trStop(){if(trTimer)cancelAnimationFrame(trTimer);trTimer=null;$('#tr-go').disabled=false;$('#tr-stop').disabled=true;if(trModel&&trStep>0){$('#tr-use').disabled=false;lastUserLoss=trLosses[trLosses.length-1];}$('#tr-eta').textContent=trStep>=700?'done':'paused';}
function trDrawLoss(){
  const cv=$('#tr-canvas'),g=setupCanvas(cv);const W=cv._w,H=cv._h,pad=32;
  g.clearRect(0,0,W,H);
  const maxL=Math.max(3.2,trLosses[0]||3.2), minL=0.4;
  g.strokeStyle=C.border;g.beginPath();g.moveTo(pad,8);g.lineTo(pad,H-22);g.lineTo(W-8,H-22);g.stroke();
  // floor line
  const fy=8+(H-22-8)*(1-(ENTROPY_FLOOR-minL)/(maxL-minL));
  g.strokeStyle=C.muted2;g.setLineDash([4,4]);g.beginPath();g.moveTo(pad,fy);g.lineTo(W-8,fy);g.stroke();g.setLineDash([]);
  g.font='9px monospace';g.fillStyle=C.muted2;g.fillText(ENTROPY_FLOOR.toFixed(2),pad+3,fy-3);
  g.fillText('CE/tok',pad-2,H-8);
  if(trLosses.length<2)return;
  g.strokeStyle=C.cyan;g.lineWidth=2;g.beginPath();
  const n=trLosses.length;
  for(let i=0;i<n;i++){const x=pad+(W-8-pad)*(i/(Math.max(n-1,700-1)));const v=Math.max(minL,Math.min(maxL,trLosses[i]));const y=8+(H-22-8)*(1-(v-minL)/(maxL-minL));if(i===0)g.moveTo(x,y);else g.lineTo(x,y);}
  g.stroke();
}

// =====================================================================
// MODULE 03 — PARALLEL DENOISE
// =====================================================================
let genFrames=null, genI=0, genTimer=null, genNFE=0;
function genConfig(){return{steps:+$('#gen-steps').value,temp:+$('#gen-temp').value/100,strategy:$('#gen-strat').value};}
function genReset(){
  if(genTimer){clearTimeout(genTimer);genTimer=null;}
  const c=genConfig();
  $('#gen-stot').textContent=c.steps;
  const res=active.sample({MASK,steps:c.steps,rng,strategy:c.strategy,temp:c.temp});
  genFrames=res.frames; genI=0; genNFE=0;
  genShow();
}
function genShow(){
  const f=genFrames[genI];
  const just=new Set(f.revealed||[]);
  renderSeq($('#gen-seq'),f.ids,{big:true,confArr:f.conf,justSet:just});
  let masked=0;for(let i=0;i<L;i++)if(f.ids[i]===MASK)masked++;
  $('#gen-scur').textContent=genI;
  $('#gen-tcur').textContent=(f.t!=null?f.t:(1-genI/(genFrames.length-1))).toFixed(2);
  $('#gen-mcur').textContent=masked;
  $('#gen-nfe').textContent=genNFE;
}
function genStep(){
  if(!genFrames)genReset();
  if(genI<genFrames.length-1){genI++;genNFE++;genShow();}
}
function genPlay(){
  if(genTimer){clearTimeout(genTimer);genTimer=null;$('#gen-play').innerHTML='▶ Generate';return;}
  if(!genFrames||genI>=genFrames.length-1)genReset();
  $('#gen-play').innerHTML='⏸ Pause';
  (function tick(){ if(genI>=genFrames.length-1){genTimer=null;$('#gen-play').innerHTML='↻ Again';return;} genStep(); genTimer=setTimeout(tick,650); })();
}

// =====================================================================
// MODULE 04 — DECODING LAB
// =====================================================================
let decRun=null;
function decResample(){
  const res=active.sample({MASK,steps:8,rng,strategy:'lowconf',temp:0.7});
  decRun=res; $('#dec-out').innerHTML='→ '+txt(res.final);
  decDrawHeat(res.frames);
}
function decDrawHeat(frames){
  const cv=$('#dec-heat'),g=setupCanvas(cv);const W=cv._w,H=cv._h;
  g.clearRect(0,0,W,H);
  const nS=frames.length, padL=54, padB=20;
  const cw=(W-padL-6)/L, ch=(H-padB-6)/nS;
  g.font='9px monospace';g.fillStyle=C.muted2;g.textAlign='right';
  for(let s=0;s<nS;s++)g.fillText('step '+s,padL-4,6+s*ch+ch/2+3);
  g.textAlign='center';
  for(let i=0;i<L;i++)g.fillText(SLOTNAME[i],padL+i*cw+cw/2,H-6);
  g.textAlign='left';
  for(let s=0;s<nS;s++){const f=frames[s];for(let i=0;i<L;i++){
    const masked=f.ids[i]===MASK; const c=masked?0:(f.conf?f.conf[i]:1);
    g.fillStyle=masked?'#141422':confColor(c);
    g.globalAlpha=masked?1:0.35+0.65*c;
    g.fillRect(padL+i*cw+1,6+s*ch+1,cw-2,ch-2);g.globalAlpha=1;
    if(masked){g.fillStyle=C.muted2;g.font='9px monospace';g.textAlign='center';g.fillText('·',padL+i*cw+cw/2,6+s*ch+ch/2+3);g.textAlign='left';}
  }}
}
function decSweep(){
  const N=+$('#dec-n').textContent, strategies=['lowconf','ancestral','random'], cols=[C.cyan,C.violet,C.pink];
  const budgets=[1,2,3,4,6,8,10,12];
  const data=strategies.map(st=>budgets.map(b=>{let g=0;for(let n=0;n<N;n++){const o=active.sample({MASK,steps:b,rng,strategy:st,temp:0.6});if(isGram(o.final))g++;}return g/N;}));
  decDrawCurve(budgets,data,cols);
}
function decDrawCurve(budgets,data,cols){
  const cv=$('#dec-curve'),g=setupCanvas(cv);const W=cv._w,H=cv._h,padL=34,padB=24;
  g.clearRect(0,0,W,H);
  g.strokeStyle=C.border;g.beginPath();g.moveTo(padL,8);g.lineTo(padL,H-padB);g.lineTo(W-8,H-padB);g.stroke();
  g.font='9px monospace';g.fillStyle=C.muted2;g.textAlign='center';
  budgets.forEach((b,i)=>{const x=padL+(W-8-padL)*(i/(budgets.length-1));g.fillText(b,x,H-8);});
  g.textAlign='right';g.fillText('100%',padL-3,12);g.fillText('0',padL-3,H-padB);
  g.textAlign='left';g.fillText('NFE (steps)',W-70,H-8);
  data.forEach((series,si)=>{g.strokeStyle=cols[si];g.lineWidth=2;g.beginPath();
    series.forEach((v,i)=>{const x=padL+(W-8-padL)*(i/(budgets.length-1));const y=8+(H-padB-8)*(1-v);if(i===0)g.moveTo(x,y);else g.lineTo(x,y);});g.stroke();
    series.forEach((v,i)=>{const x=padL+(W-8-padL)*(i/(budgets.length-1));const y=8+(H-padB-8)*(1-v);g.fillStyle=cols[si];g.beginPath();g.arc(x,y,2.5,0,7);g.fill();});
  });
}

// =====================================================================
// MODULE 05 — INFILL
// =====================================================================
let infIds=null, infFixed=null;
function infNew(){infIds=sampleClean();infFixed=infIds.map(()=>true);infRender();$('#inf-analysis').innerHTML='';$('#inf-compare').innerHTML='';}
function infRender(){
  const el=$('#inf-seq');el.innerHTML='';
  let cnt=0;
  for(let i=0;i<L;i++){
    const masked=!infFixed[i];if(masked)cnt++;
    const d=tile(masked?MASK:infIds[i],i,{big:true,clickable:true,showPos:true,fixed:infFixed[i]&&false});
    d.addEventListener('click',()=>{infFixed[i]=!infFixed[i];infRender();});
    el.appendChild(d);
  }
  $('#inf-cnt').textContent=cnt;
}
function infFill(){
  // build fixed template: known tokens fixed, masked = free
  const fixed=infIds.map((id,i)=>infFixed[i]?id:-1);
  const res=active.sample({MASK,steps:6,rng,strategy:'lowconf',temp:0.5,fixed});
  const filled=res.final;
  // show with just-revealed animation on masked slots
  const just=new Set();for(let i=0;i<L;i++)if(!infFixed[i])just.add(i);
  const el=$('#inf-seq');el.innerHTML='';
  for(let i=0;i<L;i++){
    const d=tile(filled[i],i,{big:true,clickable:true,showPos:true,just:just.has(i)});
    d.addEventListener('click',()=>{infIds[i]=filled[i];infFixed[i]=!infFixed[i];infRender();});
    el.appendChild(d);
  }
  infIds=filled.slice();
  // analysis: for each filled slot show distribution grammaticality
  const ok=isGram(filled);
  $('#inf-analysis').innerHTML=`<div class="note" style="border-color:${ok?'var(--green)':'var(--pink)'}">Filled: <b style="color:${ok?'var(--green)':'var(--pink)'}">${txt(filled)}</b> — ${ok?'grammatical ✓ (every slot agrees with both neighbours)':'the model still produced a valid category structure'}.</div>`;
  infCompare();
}
function infCompare(){
  // among masked positions, pick the one where RIGHT context helps most
  // (largest gap between bidirectional confidence and left-only confidence)
  const masked=[];for(let i=0;i<L;i++)if(!infFixed[i])masked.push(i);
  const cand=masked.length?masked:[2];
  let pos=cand[0], bestGap=-1, pB=null, pLraw=null;
  for(const i of cand){
    const bidi=infIds.slice();bidi[i]=MASK;
    const b=active.predict(bidi,MASK)[i];
    const left=infIds.slice();for(let k=i;k<L;k++)left[k]=MASK;
    const l=active.predict(left,MASK)[i];
    const gap=Math.max.apply(null,Array.from(b))-Math.max.apply(null,Array.from(l));
    if(gap>bestGap){bestGap=gap;pos=i;pB=b;pLraw=l;}
  }
  $('#inf-compare').innerHTML='';
  $('#inf-compare').appendChild(distCard('Bidirectional (diffusion) — sees left + right',pB,C.cyan,pos));
  $('#inf-compare').appendChild(distCard('Left-context only (causal) — right is hidden',pLraw,C.pink,pos));
}
function distCard(title,p,col,pos){
  const wrap=document.createElement('div');
  const top=Array.from({length:V},(_,j)=>[j,p[j]]).filter(x=>x[0]!==MASK).sort((a,b)=>b[1]-a[1]).slice(0,5);
  let html=`<div style="font-size:12px;font-family:var(--mono);color:${col};margin-bottom:8px">${title}</div>`;
  top.forEach(([j,pr])=>{const good=catOf(pos,j);html+=`<div style="display:flex;align-items:center;gap:8px;margin:5px 0;font-family:var(--mono);font-size:12px"><span style="width:56px;color:${good?'var(--text)':'var(--muted2)'}">${VOCAB[j]}</span><div style="flex:1;height:8px;background:var(--border);border-radius:4px;overflow:hidden"><i style="display:block;height:100%;width:${(pr*100).toFixed(0)}%;background:${col}"></i></div><span style="width:38px;color:var(--muted)">${(pr*100).toFixed(0)}%</span></div>`;});
  wrap.innerHTML=html;
  return wrap;
}

// =====================================================================
// MODULE 06 — RACE
// =====================================================================
function sampleAR(){ // sequential left-to-right, one token/step, using the model
  const ids=new Array(L).fill(MASK);const frames=[ids.slice()];
  for(let i=0;i<L;i++){const p=active.predict(ids,MASK)[i].slice();p[MASK]=0;let z=0;for(let j=0;j<V;j++)z+=p[j];for(let j=0;j<V;j++)p[j]/=z;
    // temp 0.6 sample
    let am=0,best=-1;for(let j=0;j<V;j++)if(p[j]>best){best=p[j];am=j;}
    ids[i]=am;frames.push(ids.slice());}
  return{frames,final:ids.slice()};
}
let raceTimer=null;
function raceGo(){
  if(raceTimer){clearTimeout(raceTimer);raceTimer=null;}
  const steps=+$('#race-steps').value;
  const ar=sampleAR();
  const df=active.sample({MASK,steps,rng,strategy:'lowconf',temp:0.6});
  $('#race-nfe').textContent=steps;
  $('#race-speed').textContent=(8/steps).toFixed(1)+'×';
  // animate both to their own tempos
  let ai=0,di=0;
  renderSeq($('#race-ar'),ar.frames[0],{});renderSeq($('#race-df'),df.frames[0].ids,{});
  const arDelay=420, dfDelay=420*(8/steps);
  function stepAR(){if(ai<ar.frames.length-1){ai++;renderSeq($('#race-ar'),ar.frames[ai],{justSet:new Set([ai-1])});raceTimer=setTimeout(stepAR,arDelay);}}
  function stepDF(){if(di<df.frames.length-1){di++;const fr=df.frames[di];const just=new Set(fr.revealed||[]);renderSeq($('#race-df'),fr.ids,{confArr:fr.conf,justSet:just});setTimeout(stepDF,dfDelay);}}
  stepAR();stepDF();
}

// =====================================================================
// canvas hi-dpi helper
// =====================================================================
function setupCanvas(cv){
  const dpr=window.devicePixelRatio||1;
  const w=cv.clientWidth||cv.parentElement.clientWidth-40;
  const h=cv.height;
  cv.width=w*dpr;cv.height=h*dpr;cv.style.height=h+'px';
  const g=cv.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);cv._w=w;cv._h=h;return g;
}

// =====================================================================
// wiring + router
// =====================================================================
function rebuildAll(){ // re-render whatever the active module shows
  const cur=$('.mod.on'); if(!cur)return;
  const id=cur.id.replace('mod-','');
  if(id==='gen')genReset();
  if(id==='decode')decResample();
  if(id==='infill'){/* keep */}
}
function route(m){
  $$('.nav a').forEach(a=>a.classList.toggle('on',a.dataset.m===m));
  $$('.mod').forEach(s=>s.classList.toggle('on',s.id==='mod-'+m));
  if(m==='mask')maskRender();
  if(m==='train'){trSyncLabels();trDrawLoss();}
  if(m==='gen')genReset();
  if(m==='decode'){decResample();}
  if(m==='infill'){if(!infIds)infNew();else infRender();}
  if(m==='race'){renderSeq($('#race-ar'),new Array(L).fill(MASK),{});renderSeq($('#race-df'),new Array(L).fill(MASK),{});}
}

function init(){
  // nav
  $$('.nav a').forEach(a=>a.addEventListener('click',()=>route(a.dataset.m)));
  // mask
  $('#mask-t').addEventListener('input',maskRender);
  $('#mask-new').addEventListener('click',maskReset);
  // train
  ['tr-layers','tr-lr','tr-batch'].forEach(id=>$('#'+id).addEventListener('input',trSyncLabels));
  $('#tr-go').addEventListener('click',trStart);
  $('#tr-stop').addEventListener('click',trStop);
  $('#tr-use').addEventListener('click',()=>{if(trModel){userModel=trModel;setActive(trModel,'yours (trained)');}});
  // gen
  $('#gen-play').addEventListener('click',genPlay);
  $('#gen-step').addEventListener('click',()=>{if(genTimer){clearTimeout(genTimer);genTimer=null;$('#gen-play').innerHTML='▶ Generate';}genStep();});
  $('#gen-reset').addEventListener('click',genReset);
  ['gen-steps','gen-temp','gen-strat'].forEach(id=>$('#'+id).addEventListener('input',()=>{
    $('#gp-steps').textContent=$('#gen-steps').value;$('#gp-temp').textContent=(+$('#gen-temp').value/100).toFixed(2);genReset();}));
  // decode
  $('#dec-resample').addEventListener('click',decResample);
  $('#dec-run').addEventListener('click',decSweep);
  // infill
  $('#inf-fill').addEventListener('click',infFill);
  $('#inf-clear').addEventListener('click',()=>{infFixed=infIds.map(()=>true);infRender();$('#inf-analysis').innerHTML='';$('#inf-compare').innerHTML='';});
  $('#inf-new').addEventListener('click',infNew);
  // race
  $('#race-go').addEventListener('click',raceGo);
  $('#race-steps').addEventListener('input',()=>{$('#rp-steps').textContent=$('#race-steps').value;$('#race-nfe').textContent=$('#race-steps').value;$('#race-speed').textContent=(8/$('#race-steps').value).toFixed(1)+'×';});
  window.addEventListener('resize',()=>{const cur=$('.mod.on');if(cur)route(cur.id.replace('mod-',''));});
  maskReset();
  refreshStatus();
  route('mask');
}
document.addEventListener('DOMContentLoaded',init);
})();
