/* ===================== DiffuLM Lab — application ========================= */
const D = window.DiffuLM;
const V = D.VOCAB, L = D.SEQLEN;

/* -------- token categories (for coloring only) -------- */
const CAT = {
  det:new Set(['a','the','two','many']),
  adj:new Set(['red','blue','big','small']),
  noun:new Set(['cat','dog','bird','fox','cats','dogs','birds','foxes']),
  verb:new Set(['sees','likes','hears','chases','see','like','hear','chase']),
};
function catOf(id){const w=V.itos[id];if(w.startsWith('['))return'special';for(const k in CAT)if(CAT[k].has(w))return k;return'special';}
const CATCOL={det:'#57b6ff',adj:'#a78bfa',noun:'#4fe1c4',verb:'#ffb454',special:'#5b6b83',mask:'#2a3448'};
function colorFor(id){return id===V.MASK?CATCOL.mask:CATCOL[catOf(id)];}

/* -------- global app state -------- */
const App = {
  model:null, opt:null, trainSteps:0, lossHist:[], accHist:[], elapsed:0,
  cfg:{D:48,H:3,Layers:2,V:V.V,L:L},
  get trained(){return App.trainSteps>=200;},
};
function ensureModel(){
  if(!App.model){ D.setSeed(42); App.model=new D.DiffuTransformer(App.cfg);
    App.opt=new D.Adam(App.model.params,4e-3,0.9,0.999,1e-4); }
}
function evalValid(n){ // fraction of generated samples that are grammatically valid
  ensureModel(); let g=0;
  for(let b=0;b<n;b++){ if(D.isGrammatical(D.generate(App.model,{steps:6,temp:0.6,strategy:'confidence'}).ids))g++; }
  return n?g/n:0;
}

/* -------- tiny helpers -------- */
function $(s,r){return (r||document).querySelector(s);}
function elFrom(html){const t=document.createElement('template');t.innerHTML=html.trim();return t.content.firstChild;}
function fmt(x,d){return x.toFixed(d===undefined?2:d);}
function setState(){ const el=$('#mstate'); if(!el)return;
  if(App.trained){ el.className='modelstate ok'; el.textContent='● model trained · '+App.trainSteps+' steps'; }
  else { el.className='modelstate no'; el.textContent='○ model untrained'; }
  document.querySelectorAll('[data-needtrain]').forEach(g=>{ g.style.display=App.trained?'none':'block'; });
  document.querySelectorAll('[data-needmodel]').forEach(g=>{ g.style.display=App.trained?'block':'none'; });
}

/* -------- token-sequence renderer -------- */
function renderSeq(host, ids, opts){
  opts=opts||{}; const reveal=opts.reveal||new Set(); const fixed=opts.fixed||new Set();
  const conf=opts.conf; host.innerHTML='';
  const seq=elFrom('<div class="seq"></div>');
  for(let i=0;i<ids.length;i++){ const id=ids[i]; const w=V.itos[id];
    let cls='cell'; const sp=w.startsWith('[');
    if(id===V.MASK)cls+=' mask'; else if(fixed.has(i))cls+=' fixed'; else if(reveal.has(i))cls+=' reveal'; else if(sp)cls+=' special';
    const label=id===V.MASK?'▧':(sp?w.replace(/[\[\]]/g,''):w);
    const c=elFrom('<div class="'+cls+'"><span class="pos">'+i+'</span>'+label+'</div>');
    if(id!==V.MASK && !sp) c.style.color=colorFor(id);
    if(conf && conf[i]!==undefined && id!==V.MASK){ const bar=elFrom('<div class="cf"></div>'); bar.style.width=Math.round(conf[i]*100)+'%'; bar.style.background=colorFor(id); c.appendChild(bar); }
    seq.appendChild(c);
  }
  host.appendChild(seq);
}

/* ============================ MODULE DEFS =============================== */
const MODULES=[];

/* ---- 01 Forward Corruption ---- */
MODULES.push({n:'01',id:'corrupt',name:'Forward Process',build(p){
  p.innerHTML=`
  <h2 class="mod">The forward process — masking as diffusion</h2>
  <p class="lede">Autoregressive models like GPT and Claude write text <b>one token at a time, left to right</b>. Diffusion language models do something radically different: they define a <b>forward "noising" process</b> that gradually destroys a sentence, then train a network to <b>reverse</b> it. For <b>masked</b> discrete diffusion (the LLaDA recipe), noising is simple — at noise level <code class="inline">t</code>, each token is independently replaced by <code class="inline">[MASK]</code> with probability <code class="inline">t</code>. At <code class="inline">t=0</code> you have clean text; at <code class="inline">t=1</code> everything is masked.</p>
  <div class="card">
    <h3>q(x<sub>t</sub> | x<sub>0</sub>) — drag the noise level<span class="tag">absorbing / masking process</span></h3>
    <div class="controls">
      <div class="ctl" style="flex:1;min-width:260px"><label>noise level t <b id="tval">0.40</b></label><input type="range" id="tslider" min="0" max="1" step="0.01" value="0.40"></div>
      <button class="btn sm" id="newsent">new sentence</button>
    </div>
    <div id="corseq"></div>
    <div class="legend">
      <span><i class="sw" style="background:#4fe1c4"></i>noun</span>
      <span><i class="sw" style="background:#ffb454"></i>verb</span>
      <span><i class="sw" style="background:#57b6ff"></i>determiner</span>
      <span><i class="sw" style="background:#a78bfa"></i>adjective</span>
      <span><i class="sw" style="background:#2a3448;border-style:dashed"></i>[MASK]</span>
    </div>
    <div class="stat" style="margin-top:6px"><b id="mfrac">3</b>/8 tokens masked (<b id="mpct">40</b>% noise)</div>
  </div>
  <div class="card">
    <h3>The full noising trajectory<span class="tag">t : 0 → 1</span></h3>
    <p class="note">Each row is a higher noise level. A cell stays lit while its token survives and goes dark the moment it's masked — an <b>absorbing</b> process: once a token becomes <code class="inline">[MASK]</code> it stays masked as <code class="inline">t</code> grows. Training draws a <b>random</b> <code class="inline">t</code> every step, so the denoiser learns to repair sentences at every corruption level at once.</p>
    <canvas id="ladder" width="900" height="300"></canvas>
  </div>
  <div class="callout"><b>Why this matters.</b> Because masking is per-token and order-agnostic, the reverse (generation) process is free to fill positions in <b>any order</b> and to use context on <b>both sides</b> of a gap — the two properties that give diffusion LMs parallel decoding and native infilling. The next modules train the reverse process and put both to work.</div>`;
  let sent=D.sampleSentence(); let rvec=sent.map(()=>D.rnd());
  const tslider=$('#tslider',p), tval=$('#tval',p), seqHost=$('#corseq',p);
  function maskedIds(t){ return sent.map((id,i)=> (i>0&&i<7&&rvec[i]<t)?V.MASK:id ); }
  function draw(){
    const t=parseFloat(tslider.value); tval.textContent=fmt(t,2);
    const ids=maskedIds(t); renderSeq(seqHost,ids);
    const nm=ids.filter(x=>x===V.MASK).length; $('#mfrac',p).textContent=nm; $('#mpct',p).textContent=Math.round(t*100);
    drawLadder();
  }
  function drawLadder(){
    const cv=$('#ladder',p),ctx=cv.getContext('2d'); const Wc=cv.width,Hc=cv.height; ctx.clearRect(0,0,Wc,Hc);
    const rows=16, cols=8; const padL=54,padT=10; const cw=(Wc-padL-10)/cols, ch=(Hc-padT-24)/rows;
    for(let r=0;r<rows;r++){ const t=r/(rows-1);
      ctx.fillStyle='#5b6b83'; ctx.font='10px monospace'; ctx.textAlign='right';
      ctx.fillText('t='+t.toFixed(2),padL-8,padT+r*ch+ch/2+3);
      for(let c=0;c<cols;c++){ const id=sent[c]; const masked=(c>0&&c<7&&rvec[c]<t);
        const x=padL+c*cw,y=padT+r*ch;
        ctx.fillStyle=masked?'#0e1420':colorFor(id); ctx.globalAlpha=masked?1:0.9;
        ctx.fillRect(x+1,y+1,cw-2,ch-2); ctx.globalAlpha=1;
        if(masked){ctx.strokeStyle='#233145';ctx.strokeRect(x+1,y+1,cw-2,ch-2);}
      }
    }
    ctx.fillStyle='#8a99b1';ctx.font='10px monospace';ctx.textAlign='center';
    for(let c=0;c<cols;c++)ctx.fillText(String(c),padL+c*cw+cw/2,Hc-8);
  }
  tslider.oninput=draw;
  $('#newsent',p).onclick=()=>{sent=D.sampleSentence();rvec=sent.map(()=>D.rnd());draw();};
  draw();
}});

/* ---- 02 Train the Denoiser ---- */
MODULES.push({n:'02',id:'train',name:'Train Denoiser',build(p){
  p.innerHTML=`
  <h2 class="mod">Train the denoiser — a real bidirectional transformer</h2>
  <p class="lede">This trains an actual transformer <b>live in your browser</b> on a hand-written autodiff engine — no TensorFlow, no WebGL, no network calls. The objective is pure masked diffusion: draw a sentence, pick a random noise level <code class="inline">t</code>, mask that fraction of tokens, and predict the originals. Crucially the attention is <b>non-causal</b> — every position sees every other, so the model can use both left and right context. Watch the samples go from noise to grammar.</p>
  <div class="grid2">
    <div class="card">
      <h3>Training<span class="tag">masked cross-entropy · Adam</span></h3>
      <div class="controls">
        <div class="ctl"><label>learning rate <b id="lrv">4.0e-3</b></label><input type="range" id="lr" min="1" max="8" step="0.5" value="4"></div>
        <div class="ctl"><label>batch size <b id="bsv">16</b></label><input type="range" id="bs" min="4" max="24" step="2" value="16"></div>
        <div class="ctl"><label>target steps <b id="msv">700</b></label><input type="range" id="ms" min="300" max="1200" step="100" value="700"></div>
      </div>
      <div class="row" style="margin-top:10px">
        <button class="btn primary" id="go">▶ Train</button>
        <button class="btn" id="pause" disabled>❚❚ Pause</button>
        <button class="btn" id="reset">↺ Reset</button>
      </div>
      <div class="statgrid">
        <div class="kpi"><div class="v" id="k_step">0</div><div class="k">step</div></div>
        <div class="kpi"><div class="v" id="k_loss">—</div><div class="k">loss</div></div>
        <div class="kpi"><div class="v" id="k_acc">—</div><div class="k">valid samples</div></div>
        <div class="kpi"><div class="v" id="k_par">—</div><div class="k">parameters</div></div>
      </div>
      <canvas id="losscv" width="520" height="230" style="margin-top:14px"></canvas>
      <div class="legend"><span><i class="sw" style="background:#ff6b6b"></i>training loss</span><span><i class="sw" style="background:#4fe1c4"></i>valid-sample % (grammatical generations)</span></div>
    </div>
    <div class="card">
      <h3>Live samples<span class="tag">generated every 40 steps</span></h3>
      <p class="note">Sampled from all-<code class="inline">[MASK]</code> with 8 denoising steps. Green = grammatically valid under the toy grammar (correct number agreement, structure). Early on it's noise; watch agreement emerge.</p>
      <div class="samples" id="samples"><div class="ln b">— press Train to begin —</div></div>
      <div class="callout" style="margin-top:14px"><b>The engine.</b> A ~250-line reverse-mode autodiff: <code class="inline">matmul</code>, <code class="inline">layernorm</code>, multi-head <b>bidirectional</b> attention (full softmax, no causal mask), GELU MLP, weight-tied unembedding, masked cross-entropy, Adam. Training is chunked across animation frames so the page stays live.</div>
    </div>
  </div>`;
  const lr=$('#lr',p),bs=$('#bs',p),ms=$('#ms',p);
  lr.oninput=()=>{$('#lrv',p).textContent=(parseFloat(lr.value)*1e-3).toExponential(1);};
  bs.oninput=()=>{$('#bsv',p).textContent=bs.value;};
  ms.oninput=()=>{$('#msv',p).textContent=ms.value;};
  let running=false, raf=null, t0=0;
  ensureModel(); $('#k_par',p).textContent=App.model.numParams().toLocaleString();
  function drawLoss(){
    const cv=$('#losscv',p),ctx=cv.getContext('2d');const Wc=cv.width,Hc=cv.height;ctx.clearRect(0,0,Wc,Hc);
    const pad=32; ctx.strokeStyle='#233145';ctx.lineWidth=1;
    ctx.strokeRect(pad,8,Wc-pad-8,Hc-pad-8);
    const H=App.lossHist; if(H.length<2){return;}
    const maxL=Math.max(...H.slice(0,50),2.0)||2, n=H.length;
    const X=i=>pad+(i/(Math.max(n-1,1)))*(Wc-pad-8);
    const Yl=v=>8+(1-Math.min(v/maxL,1))*(Hc-pad-8);
    const Ya=v=>8+(1-v)*(Hc-pad-8);
    // grid y labels
    ctx.fillStyle='#5b6b83';ctx.font='9px monospace';ctx.textAlign='right';
    ctx.fillText('0%',pad-4,Hc-pad-8);ctx.fillText('100%',pad-4,14);
    // loss
    ctx.strokeStyle='#ff6b6b';ctx.lineWidth=1.6;ctx.beginPath();
    H.forEach((v,i)=>{const x=X(i),y=Yl(v);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
    // acc
    ctx.strokeStyle='#4fe1c4';ctx.lineWidth=1.6;ctx.beginPath();
    App.accHist.forEach((pt)=>{const x=X(pt.i),y=Ya(pt.v);pt===App.accHist[0]?ctx.moveTo(x,y):ctx.lineTo(x,y);});ctx.stroke();
    ctx.fillStyle='#5b6b83';ctx.textAlign='center';ctx.fillText('step '+App.trainSteps,Wc/2,Hc-10);
  }
  function refreshSamples(){
    const host=$('#samples',p);host.innerHTML='';
    for(let i=0;i<4;i++){const r=D.generate(App.model,{steps:8,temp:0.6});const ok=D.isGrammatical(r.ids);
      const txt=r.text.replace(/\[BOS\]|\[EOS\]/g,'').trim();
      host.appendChild(elFrom('<div class="ln '+(ok?'g':'b')+'">'+(ok?'✓ ':'· ')+txt+'</div>'));}
  }
  function frame(){
    if(!running)return;
    const B=parseInt(bs.value), lrate=parseFloat(lr.value)*1e-3, target=parseInt(ms.value);
    App.opt.lr=lrate;
    for(let k=0;k<4 && App.trainSteps<target;k++){ const r=D.trainStep(App.model,App.opt,B); App.trainSteps++;
      App.lossHist.push(r.loss);
      if(App.trainSteps%40===0){ App.accHist.push({i:App.trainSteps,v:evalValid(24)}); refreshSamples(); }
    }
    App.elapsed=(performance.now()-t0)/1000;
    $('#k_step',p).textContent=App.trainSteps;
    $('#k_loss',p).textContent=App.lossHist.length?fmt(App.lossHist[App.lossHist.length-1],3):'—';
    $('#k_acc',p).textContent=App.accHist.length?Math.round(App.accHist[App.accHist.length-1].v*100)+'%':'—';
    drawLoss(); setState();
    if(App.trainSteps>=target){ stop(); refreshSamples(); }
    else raf=requestAnimationFrame(frame);
  }
  function start(){ if(running)return; running=true; t0=performance.now()-App.elapsed*1000;
    $('#go',p).disabled=true;$('#pause',p).disabled=false; raf=requestAnimationFrame(frame); }
  function stop(){ running=false; if(raf)cancelAnimationFrame(raf); $('#go',p).disabled=false;$('#pause',p).disabled=true; }
  $('#go',p).onclick=start;
  $('#pause',p).onclick=stop;
  $('#reset',p).onclick=()=>{ stop(); App.model=null;App.opt=null;App.trainSteps=0;App.lossHist=[];App.accHist=[];App.elapsed=0;
    ensureModel(); $('#k_step',p).textContent='0';$('#k_loss',p).textContent='—';$('#k_acc',p).textContent='—';
    $('#k_par',p).textContent=App.model.numParams().toLocaleString();
    $('#samples',p).innerHTML='<div class="ln b">— press Train to begin —</div>'; drawLoss(); setState(); };
  drawLoss();
  if(App.lossHist.length){ $('#k_step',p).textContent=App.trainSteps;$('#k_loss',p).textContent=fmt(App.lossHist[App.lossHist.length-1],3);
    if(App.accHist.length)$('#k_acc',p).textContent=Math.round(App.accHist[App.accHist.length-1].v*100)+'%'; refreshSamples(); }
}});

/* ---- shared "needs training" banner ---- */
function needTrainBanner(){return `<div data-needtrain class="warnbox">This module runs the model you train in <b>Module 02 · Train Denoiser</b>. <button class="btn sm" id="jumptrain" style="margin-left:8px">Go train it →</button></div>`;}
function wireJump(p){const b=$('#jumptrain',p); if(b)b.onclick=()=>selectTab(1);}

/* ---- 03 Parallel Denoising ---- */
MODULES.push({n:'03',id:'denoise',name:'Parallel Denoise',build(p){
  p.innerHTML=`
  <h2 class="mod">Reverse diffusion — generate by denoising, in parallel</h2>
  <p class="lede">Now the payoff. Start from a sequence that is <b>entirely <code class="inline">[MASK]</code></b> and run the trained denoiser for a few steps. Each step it predicts <b>every</b> masked position at once, then <b>commits</b> only its most confident guesses and re-masks the rest for the next pass (LLaDA's confidence remasking). Unlike an autoregressive model, the whole sentence updates simultaneously and positions can be filled in <b>any order</b>.</p>
  `+needTrainBanner()+`
  <div data-needmodel style="display:none">
  <div class="card">
    <div class="controls">
      <div class="ctl"><label>denoising steps T <b id="dsv">8</b></label><input type="range" id="ds" min="1" max="16" step="1" value="8"></div>
      <div class="ctl"><label>temperature <b id="dtv">0.7</b></label><input type="range" id="dt" min="0" max="1.2" step="0.05" value="0.7"></div>
      <div class="ctl"><label>remasking</label><select id="dstrat"><option value="confidence">confidence-first</option><option value="random">random order</option></select></div>
      <div class="ctl" style="justify-content:end"><label>&nbsp;</label><button class="btn primary" id="denoise">▶ Denoise from noise</button></div>
    </div>
    <div style="margin-top:14px" id="dseq"></div>
    <div class="stat" id="dstatus" style="margin-top:6px">step 0 / 0</div>
    <div class="legend">
      <span><i class="sw" style="background:#2a3448;border-style:dashed"></i>still masked</span>
      <span><i class="sw" style="background:#4fe1c4"></i>revealed this step</span>
      <span>bar = model confidence</span>
    </div>
  </div>
  <div class="card">
    <h3>Reveal timeline<span class="tag">who got filled, and when</span></h3>
    <p class="note">Each row is one denoising step; each column a position. A cell lights up in the step its token was committed — read top-to-bottom to see the <b>any-order</b> fill schedule. Confidence-first tends to lock in structural anchors first, then resolve the agreement-constrained slots.</p>
    <canvas id="dtl" width="900" height="240"></canvas>
  </div>
  </div>`;
  wireJump(p);
  ['ds','dt'].forEach(id=>{const s=$('#'+id,p);s.oninput=()=>{$('#'+id.replace('d','d')+'v',p);};});
  $('#ds',p).oninput=()=>$('#dsv',p).textContent=$('#ds',p).value;
  $('#dt',p).oninput=()=>$('#dtv',p).textContent=fmt(parseFloat($('#dt',p).value),2);
  let trace=null, anim=null;
  function run(){
    if(!App.trained)return; if(anim)clearInterval(anim);
    const steps=parseInt($('#ds',p).value),temp=parseFloat($('#dt',p).value),strat=$('#dstrat',p).value;
    const r=D.generate(App.model,{steps,temp,strategy:strat}); trace=r.trace;
    let s=0;
    const show=()=>{
      const fr=trace[s]; const reveal=new Set(fr.reveal);
      renderSeq($('#dseq',p),fr.ids,{reveal,conf:fr.conf});
      $('#dstatus',p).textContent='step '+(s+1)+' / '+trace.length+(s===trace.length-1?'  ·  '+(D.isGrammatical(fr.ids)?'✓ grammatical':'· ungrammatical'):'');
      drawTL(s);
    };
    show(); anim=setInterval(()=>{ s++; if(s>=trace.length){clearInterval(anim);anim=null;return;} show(); }, 520);
  }
  function drawTL(upto){
    const cv=$('#dtl',p),ctx=cv.getContext('2d');const Wc=cv.width,Hc=cv.height;ctx.clearRect(0,0,Wc,Hc);
    if(!trace)return; const rows=trace.length,cols=8; const padL=48,padT=8;
    const cw=(Wc-padL-10)/cols, ch=Math.min(26,(Hc-padT-20)/rows);
    // track when each pos revealed
    const filledAt=new Array(cols).fill(-1);
    for(let r=0;r<rows;r++){ for(const pos of trace[r].reveal) if(filledAt[pos]<0)filledAt[pos]=r; }
    for(let r=0;r<rows;r++){ if(r>upto)ctx.globalAlpha=0.18; else ctx.globalAlpha=1;
      ctx.fillStyle='#5b6b83';ctx.font='9px monospace';ctx.textAlign='right';ctx.fillText('step '+(r+1),padL-6,padT+r*ch+ch/2+3);
      for(let c=0;c<cols;c++){ const id=trace[r].ids[c]; const justFilled=filledAt[c]===r; const isMask=id===V.MASK;
        const x=padL+c*cw,y=padT+r*ch;
        ctx.fillStyle=isMask?'#0e1420':colorFor(id);
        ctx.fillRect(x+1,y+1,cw-2,ch-2);
        if(justFilled){ctx.strokeStyle='#4fe1c4';ctx.lineWidth=2;ctx.strokeRect(x+1,y+1,cw-2,ch-2);}
        else{ctx.strokeStyle='#233145';ctx.lineWidth=1;ctx.strokeRect(x+1,y+1,cw-2,ch-2);}
      } }
    ctx.globalAlpha=1;
  }
  $('#denoise',p).onclick=run;
}});

/* ---- 04 Steps vs Quality ---- */
MODULES.push({n:'04',id:'tradeoff',name:'Steps ↔ Quality',build(p){
  p.innerHTML=`
  <h2 class="mod">The knob that makes diffusion LMs fast — steps vs quality</h2>
  <p class="lede">An autoregressive model of length <b>L</b> needs <b>L sequential forward passes</b> to write a sentence — one per token. A diffusion LM needs only <b>T</b> passes, and <b>T is yours to choose</b>, independent of length. Push T down and generation gets faster but cruder; push it up and quality climbs. This module measures that curve on the model you trained by generating many samples at each T and scoring grammaticality.</p>
  `+needTrainBanner()+`
  <div data-needmodel style="display:none">
  <div class="card">
    <div class="controls">
      <div class="ctl"><label>temperature <b id="q_tv">0.6</b></label><input type="range" id="q_t" min="0" max="1.2" step="0.05" value="0.6"></div>
      <div class="ctl"><label>samples per T <b id="q_kv">50</b></label><input type="range" id="q_k" min="20" max="120" step="10" value="50"></div>
      <div class="ctl" style="justify-content:end"><label>&nbsp;</label><button class="btn primary" id="q_run">▶ Run sweep</button></div>
    </div>
    <canvas id="qcv" width="900" height="320" style="margin-top:12px"></canvas>
    <div class="legend">
      <span><i class="sw" style="background:#4fe1c4"></i>confidence-first remasking</span>
      <span><i class="sw" style="background:#a78bfa"></i>random remasking</span>
      <span>x = denoising steps T (= forward passes)</span>
    </div>
    <div class="statgrid">
      <div class="kpi"><div class="v" id="q_best">—</div><div class="k">T for ≥95% valid</div></div>
      <div class="kpi"><div class="v" id="q_ar">8</div><div class="k">AR passes (=L)</div></div>
      <div class="kpi"><div class="v" id="q_speed">—</div><div class="k">speedup vs AR</div></div>
      <div class="kpi"><div class="v" id="q_one">—</div><div class="k">valid @ T=1</div></div>
    </div>
  </div>
  <div class="callout"><b>Read the curve.</b> With confidence-first remasking, quality saturates after only a handful of steps — so you can generate a full sentence in far fewer passes than its length. That is exactly why diffusion decoders (Mercury, Gemini Diffusion, LLaDA) advertise high tokens/sec: <b>parallelism</b>. Random remasking is the ablation — commit tokens in a bad order and you need many more steps for the same quality.</div>
  </div>`;
  wireJump(p);
  $('#q_t',p).oninput=()=>$('#q_tv',p).textContent=fmt(parseFloat($('#q_t',p).value),2);
  $('#q_k',p).oninput=()=>$('#q_kv',p).textContent=$('#q_k',p).value;
  const Ts=[1,2,3,4,6,8,12,16];
  let dataC=[],dataR=[];
  function draw(progress){
    const cv=$('#qcv',p),ctx=cv.getContext('2d');const Wc=cv.width,Hc=cv.height;ctx.clearRect(0,0,Wc,Hc);
    const padL=44,padB=34,padT=12,padR=12;
    const X=t=>padL+(Math.log2(t)/Math.log2(16))*(Wc-padL-padR);
    const Y=v=>padT+(1-v)*(Hc-padT-padB);
    ctx.strokeStyle='#233145';ctx.fillStyle='#5b6b83';ctx.font='10px monospace';
    for(let g=0;g<=100;g+=25){const y=Y(g/100);ctx.strokeStyle='#18202e';ctx.beginPath();ctx.moveTo(padL,y);ctx.lineTo(Wc-padR,y);ctx.stroke();ctx.textAlign='right';ctx.fillStyle='#5b6b83';ctx.fillText(g+'%',padL-6,y+3);}
    ctx.textAlign='center';ctx.fillStyle='#5b6b83';
    Ts.forEach(t=>ctx.fillText(String(t),X(t),Hc-padB+16));
    ctx.fillText('denoising steps T  (log scale)',Wc/2,Hc-6);
    function line(data,col){ if(!data.length)return; ctx.strokeStyle=col;ctx.lineWidth=2;ctx.beginPath();
      data.forEach((d,i)=>{const x=X(d.t),y=Y(d.v);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
      data.forEach(d=>{ctx.fillStyle=col;ctx.beginPath();ctx.arc(X(d.t),Y(d.v),3,0,7);ctx.fill();}); }
    line(dataR,'#a78bfa'); line(dataC,'#4fe1c4');
  }
  function runSweep(){
    if(!App.trained)return; const temp=parseFloat($('#q_t',p).value),K=parseInt($('#q_k',p).value);
    dataC=[];dataR=[]; $('#q_run',p).disabled=true; let idx=0;
    draw();
    const tick=()=>{
      if(idx>=Ts.length){ $('#q_run',p).disabled=false; finalize(); return; }
      const t=Ts[idx];
      let gc=0,gr=0; for(let i=0;i<K;i++){ if(D.isGrammatical(D.generate(App.model,{steps:t,temp,strategy:'confidence'}).ids))gc++;
        if(D.isGrammatical(D.generate(App.model,{steps:t,temp,strategy:'random'}).ids))gr++; }
      dataC.push({t,v:gc/K}); dataR.push({t,v:gr/K}); idx++; draw(); setTimeout(tick,20);
    };
    tick();
  }
  function finalize(){
    let bestT=null; for(const d of dataC)if(d.v>=0.95){bestT=d.t;break;}
    $('#q_best',p).textContent=bestT?('T='+bestT):'>16';
    $('#q_one',p).textContent=Math.round((dataC[0]?.v||0)*100)+'%';
    $('#q_speed',p).textContent=bestT?(fmt(L/bestT,1)+'×'):'—';
    $('#q_ar',p).textContent=L;
  }
  $('#q_run',p).onclick=runSweep; draw();
}});

/* ---- 05 Infilling ---- */
MODULES.push({n:'05',id:'infill',name:'Text Infilling',build(p){
  p.innerHTML=`
  <h2 class="mod">Infilling — the superpower autoregressive models don't have</h2>
  <p class="lede">Because the denoiser reads <b>both sides</b> of every gap, you can <b>pin any tokens at any positions</b> and let the model fill the rest — text inpainting. A left-to-right model can't condition on tokens to the <b>right</b> of what it's writing; a diffusion LM does it for free. Pin a plural noun and watch the verb turn plural; pin a singular <b>verb</b> and watch the noun to its <b>left</b> resolve to singular — information flowing right-to-left.</p>
  `+needTrainBanner()+`
  <div data-needmodel style="display:none">
  <div class="card">
    <h3>Pin constraints<span class="tag">then infill the blanks</span></h3>
    <div class="row" style="margin-bottom:8px">
      <button class="btn sm" data-preset="plnoun">Pin plural noun</button>
      <button class="btn sm" data-preset="singverb">Pin singular verb (→noun)</button>
      <button class="btn sm" data-preset="twonouns">Pin both nouns</button>
      <button class="btn sm" data-preset="clear">Clear</button>
    </div>
    <div class="pinbar" id="pins"></div>
    <div class="row" style="margin-top:6px">
      <div class="ctl" style="min-width:180px"><label>temperature <b id="i_tv">0.5</b></label><input type="range" id="i_t" min="0" max="1.2" step="0.05" value="0.5"></div>
      <div style="flex:1"></div>
      <button class="btn primary" id="i_run">▶ Infill</button>
    </div>
    <div style="margin-top:14px" id="iseq"></div>
    <div class="stat" id="istatus" style="margin-top:6px">pin some tokens, then press Infill</div>
    <div class="legend"><span><i class="sw" style="background:#a78bfa"></i>pinned (your constraint)</span><span><i class="sw" style="background:#4fe1c4"></i>infilled by the model</span></div>
  </div>
  <div class="callout"><b>What to notice.</b> The model was never trained on your specific constraints — it only ever saw random masks. Yet at generation time it satisfies arbitrary pinned positions <b>and</b> keeps the grammar consistent around them, because masked-diffusion training is exactly conditional-density estimation p(masked | observed) for every possible mask pattern. That's why one diffusion LM can do unconditional generation, infilling, and editing with no task-specific fine-tuning.</div>
  </div>`;
  wireJump(p);
  const POSN=['[BOS]','det','adj','noun','verb','det','noun','[EOS]'];
  const OPTS=[ // candidate tokens offered per position (0/7 fixed specials)
    ['[BOS]'],
    ['a','the','two','many'],
    ['red','blue','big','small'],
    ['cat','dog','bird','fox','cats','dogs','birds','foxes'],
    ['sees','likes','hears','chases','see','like','hear','chase'],
    ['a','the','two','many'],
    ['cat','dog','bird','fox','cats','dogs','birds','foxes'],
    ['[EOS]'] ];
  const pinState={}; // pos -> tokenId (only user pins; 0/7 auto-anchored in generate)
  function renderPins(){
    const host=$('#pins',p);host.innerHTML='';
    for(let i=1;i<7;i++){ const on=i in pinState;
      const slot=elFrom('<div class="pinslot'+(on?' on':'')+'"><div class="pl">pos '+i+' · '+POSN[i]+'</div></div>');
      const sel=document.createElement('select');
      sel.appendChild(elFrom('<option value="">— free —</option>'));
      for(const w of OPTS[i]){const o=elFrom('<option value="'+V.stoi[w]+'">'+w+'</option>');if(on&&pinState[i]===V.stoi[w])o.selected=true;sel.appendChild(o);}
      sel.onchange=()=>{const v=sel.value;if(v==='')delete pinState[i];else pinState[i]=parseInt(v);renderPins();};
      slot.appendChild(sel);host.appendChild(slot);
    }
  }
  function run(){
    if(!App.trained)return; const temp=parseFloat($('#i_t',p).value);
    const fixed=Object.assign({},pinState);
    const r=D.generate(App.model,{steps:8,temp,strategy:'confidence',fixed});
    const fixedSet=new Set(Object.keys(fixed).map(Number));
    // animate
    let s=0; const trace=r.trace;
    const step=()=>{ const fr=trace[Math.min(s,trace.length-1)]; const reveal=new Set(fr.reveal);
      renderSeq($('#iseq',p),fr.ids,{reveal,fixed:fixedSet,conf:fr.conf});
      if(s>=trace.length-1){ const ok=D.isGrammatical(r.ids);
        $('#istatus',p).textContent=r.text.replace(/\[BOS\]|\[EOS\]/g,'').trim()+'   ·   '+(ok?'✓ agreement satisfied':'· check agreement'); return; }
      s++; setTimeout(step,460);
    };
    // show initial pinned state
    const init=new Array(8).fill(V.MASK); init[0]=V.BOS;init[7]=V.EOS; for(const k in fixed)init[k]=fixed[k];
    renderSeq($('#iseq',p),init,{fixed:fixedSet}); $('#istatus',p).textContent='infilling…'; setTimeout(step,500);
  }
  p.querySelectorAll('[data-preset]').forEach(b=>b.onclick=()=>{
    const k=b.dataset.preset; for(const key in pinState)delete pinState[key];
    if(k==='plnoun')pinState[3]=V.stoi['cats'];
    else if(k==='singverb')pinState[4]=V.stoi['sees'];
    else if(k==='twonouns'){pinState[3]=V.stoi['dog'];pinState[6]=V.stoi['birds'];}
    renderPins();
  });
  $('#i_t',p).oninput=()=>$('#i_tv',p).textContent=fmt(parseFloat($('#i_t',p).value),2);
  $('#i_run',p).onclick=run;
  renderPins();
}});

/* ---- 06 Any-order vs Left-to-right ---- */
MODULES.push({n:'06',id:'order',name:'Order Matters',build(p){
  p.innerHTML=`
  <h2 class="mod">Any-order vs left-to-right — why decode order is a design choice</h2>
  <p class="lede">Autoregressive generation is locked to one order: left to right. Diffusion generation isn't. Here we take the <b>same</b> trained bidirectional model and decode it two ways — <b>confidence-first</b> (fill the most certain positions first, in any order) versus <b>strictly left-to-right</b> (an autoregressive-style schedule, one position per pass). Same weights, same sentence budget; watch how order changes what gets committed early and how it affects validity.</p>
  `+needTrainBanner()+`
  <div data-needmodel style="display:none">
  <div class="card">
    <div class="row"><button class="btn primary" id="o_run">▶ Race the two schedules</button>
      <div class="ctl" style="min-width:180px"><label>temperature <b id="o_tv">0.4</b></label><input type="range" id="o_t" min="0" max="1.2" step="0.05" value="0.4"></div></div>
    <div class="grid2" style="margin-top:14px">
      <div><h3 style="font-size:13px;color:#4fe1c4">confidence-first (any-order)</h3><div id="o_a"></div><div class="stat" id="o_as" style="margin-top:6px"></div></div>
      <div><h3 style="font-size:13px;color:#a78bfa">left-to-right (AR-style)</h3><div id="o_b"></div><div class="stat" id="o_bs" style="margin-top:6px"></div></div>
    </div>
    <div class="stat" style="margin-top:10px">numbers on cells = the step each position was committed</div>
  </div>
  <div class="card">
    <h3>Diffusion vs autoregressive — the paradigm<span class="tag">head to head</span></h3>
    <table class="cmp">
      <tr><th>property</th><th>autoregressive (GPT / Claude)</th><th>masked diffusion (this lab / LLaDA)</th></tr>
      <tr><td>attention</td><td>causal — sees left only</td><td>bidirectional — sees both sides</td></tr>
      <tr><td>decode order</td><td>fixed left → right</td><td>any order (confidence-first)</td></tr>
      <tr><td>passes for length L</td><td>L sequential</td><td>T ≤ L, your choice</td></tr>
      <tr><td>native infilling</td><td>no (can't see the right)</td><td>yes</td></tr>
      <tr><td>can revise a token</td><td>no — committed once written</td><td>yes — re-mask &amp; redo</td></tr>
    </table>
    <div class="stat" id="o_grade" style="margin-top:12px"></div>
  </div>
  <div class="callout"><b>Honest footnote.</b> A production AR model uses a genuinely <b>causal</b> network; here we ablate our bidirectional model's <b>decode order</b> to isolate the effect of order alone. It's a clean demonstration that "left-to-right" is a choice diffusion frees you from — the property behind parallel decoding and infilling in the modules above.</div>
  </div>`;
  wireJump(p);
  $('#o_t',p).oninput=()=>$('#o_tv',p).textContent=fmt(parseFloat($('#o_t',p).value),2);
  function orderMap(trace){ const m=new Array(8).fill(-1); trace.forEach((fr,r)=>{for(const pos of fr.reveal)if(m[pos]<0)m[pos]=r+1;}); return m; }
  function renderOrdered(host,ids,om,accent){
    host.innerHTML=''; const seq=elFrom('<div class="seq"></div>');
    for(let i=0;i<ids.length;i++){ const id=ids[i];const w=V.itos[id];const sp=w.startsWith('[');
      const c=elFrom('<div class="cell'+(sp?' special':'')+'"><span class="pos">'+i+'</span>'+(sp?w.replace(/[\[\]]/g,''):w)+'</div>');
      if(!sp)c.style.color=colorFor(id);
      if(om[i]>0){c.appendChild(elFrom('<span style="position:absolute;top:3px;right:5px;font-size:9px;color:'+accent+'">'+om[i]+'</span>'));}
      seq.appendChild(c);}
    host.appendChild(seq);
  }
  function run(){
    if(!App.trained)return; const temp=parseFloat($('#o_t',p).value);
    const a=D.generate(App.model,{steps:6,temp,strategy:'confidence'});
    const b=D.generate(App.model,{steps:6,temp,strategy:'l2r'});
    renderOrdered($('#o_a',p),a.ids,orderMap(a.trace),'#4fe1c4');
    renderOrdered($('#o_b',p),b.ids,orderMap(b.trace),'#a78bfa');
    $('#o_as',p).textContent=a.text.replace(/\[BOS\]|\[EOS\]/g,'').trim()+'  ·  '+(D.isGrammatical(a.ids)?'✓':'·')+' · passes: 6';
    $('#o_bs',p).textContent=b.text.replace(/\[BOS\]|\[EOS\]/g,'').trim()+'  ·  '+(D.isGrammatical(b.ids)?'✓':'·')+' · passes: 6';
    // quick quality tally over N
    let ga=0,gb=0,N=80; for(let i=0;i<N;i++){ if(D.isGrammatical(D.generate(App.model,{steps:6,temp,strategy:'confidence'}).ids))ga++;
      if(D.isGrammatical(D.generate(App.model,{steps:6,temp,strategy:'l2r'}).ids))gb++; }
    $('#o_grade',p).innerHTML='Over '+N+' samples at 6 passes: <b style="color:#4fe1c4">'+Math.round(ga/N*100)+'% valid</b> confidence-first vs <b style="color:#a78bfa">'+Math.round(gb/N*100)+'% valid</b> left-to-right — filling the certain positions first lets the constrained ones resolve correctly.';
  }
  $('#o_run',p).onclick=run;
}});

/* ============================ shell / tabs ============================== */
const tabsEl=$('#tabs'), panelsEl=$('#panels');
// header model-state pill
const brand=document.querySelector('.brand');
brand.insertBefore(elFrom('<div class="modelstate no" id="mstate" style="margin-left:12px">○ model untrained</div>'), document.querySelector('.badge'));
let built=[];
MODULES.forEach((m,i)=>{
  const b=elFrom('<button><span class="n">'+m.n+'</span>'+m.name+'</button>');
  b.onclick=()=>selectTab(i); tabsEl.appendChild(b);
  const pan=elFrom('<div class="panel" id="pan_'+m.id+'"></div>'); panelsEl.appendChild(pan);
});
// footer
panelsEl.appendChild(elFrom(`<div class="foot">
  <span class="pill">masked discrete diffusion</span><span class="pill">bidirectional transformer</span><span class="pill">hand-written autodiff</span><span class="pill">0 dependencies</span><br><br>
  <b>DiffuLM Lab</b> reproduces the core mechanics of diffusion language models — the family behind LLaDA, Mercury and Gemini Diffusion — at a scale small enough to train live in a browser tab. The model, optimizer and generation loop are all real computation. The "language" is a compact synthetic grammar with number-agreement constraints, chosen so that bidirectional context genuinely matters and correctness is checkable. Built autonomously as a daily webapp. MIT licensed.
</div>`));
function selectTab(i){
  built.forEach&&0;
  [...tabsEl.children].forEach((b,j)=>b.classList.toggle('active',j===i));
  [...panelsEl.querySelectorAll('.panel')].forEach((pa,j)=>pa.classList.toggle('active',j===i));
  const m=MODULES[i], pan=$('#pan_'+m.id);
  if(!built[i]){ m.build(pan); built[i]=true; }
  setState();
  window.scrollTo({top:0,behavior:'smooth'});
}
selectTab(0);
setState();

/* animated logo: noise -> ordered dots */
(function(){ const host=$('#logo'); const N=16; const dots=[];
  for(let i=0;i<N;i++){ const d=document.createElement('i'); host.appendChild(d); dots.push(d); }
  let ph=0;
  function tick(){ ph+=0.02; for(let i=0;i<N;i++){ const gx=i%4,gy=(i/4)|0;
      const settle=(Math.sin(ph+i*0.5)+1)/2; const ord=(0.5-settle);
      const x=6+gx*8 + ord*10*Math.sin(i*2.3+ph*3);
      const y=6+gy*8 + ord*10*Math.cos(i*1.7+ph*3);
      const d=dots[i]; d.style.left=x+'px'; d.style.top=y+'px';
      d.style.background=settle>0.5?'#4fe1c4':'#2a3448'; d.style.opacity=0.4+settle*0.6;
  } requestAnimationFrame(tick); } tick();
})();
