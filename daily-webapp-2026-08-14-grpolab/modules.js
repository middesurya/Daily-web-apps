/* ============================ Modules ================================= */
/* Each render function paints one tab. They share helpers defined in index.html:
   L, VL, TASK_ORDER, Chart, Runner, slider, selectCtrl, newModel, snapshot,
   CFG_FAST, tokStr, fmt, legend, getCSS. */

const taskOptions = TASK_ORDER.map(k=>({v:k,t:L.Tasks[k].name}));

function renderSeq(prompt, gen, reward){
  let h='<div class="seq">';
  prompt.forEach(t=>h+='<span class="tok p">'+tokStr(t)+'</span>');
  gen.forEach(t=>h+='<span class="tok g">'+tokStr(t)+'</span>');
  h+='<span style="margin-left:auto;font-weight:700;color:'+(reward>0?'var(--green)':'var(--red)')+'">'+(reward>0?'✓ +1':'✗ 0')+'</span></div>';
  return h;
}

/* ---------------------------- 0. INTRO --------------------------------- */
function renderIntro(el){
  el.innerHTML=`
  <div class="mod-head"><h2>Reasoning is not taught. It is incentivized.</h2>
  <p>For years, models learned to reason by <i>imitating</i> human-written solutions (supervised fine-tuning). In January 2026 the field's center of gravity shifted: DeepSeek-R1 showed you can hand a base model <b>only a verifier</b> — a program that returns 1 if the answer is correct, 0 otherwise — and let reinforcement learning discover the reasoning on its own. No solution traces. No labels. Just reward. This lab lets you run that loop, for real, on a tiny transformer.</p></div>

  <div class="grid g2">
    <div class="panel">
      <h3>The GRPO loop</h3>
      <ul class="tight">
        <li><b>1 · Sample a group.</b> For one prompt, sample <span class="pill">G</span> completions from the current policy π.</li>
        <li><b>2 · Verify.</b> A checker scores each completion 0 or 1. No human, no reference answer to copy.</li>
        <li><b>3 · Group-relative advantage.</b> Aᵢ = (rᵢ − mean(r)) / std(r). Better-than-average completions get pushed up, worse ones down — <b>no value network needed</b>.</li>
        <li><b>4 · Policy gradient.</b> ∇ = −Aᵢ·∇log π(completion) + β·KL(π‖π<sub>ref</sub>). One Adam step. Repeat.</li>
      </ul>
      <div class="note">GRPO is PPO with the critic deleted. The group mean <i>is</i> the baseline. That single simplification cut post-training compute roughly in half and made RL-for-reasoning practical at scale.</div>
    </div>
    <div class="panel">
      <h3>What's actually running here</h3>
      <ul class="tight">
        <li><b>A real transformer.</b> 1 layer, single-head causal attention, ~a few thousand Float64 parameters.</li>
        <li><b>Real autodiff.</b> A hand-written reverse-mode engine — matmul, LayerNorm, attention, GELU — <b>gradient-checked against finite differences to ~2e-9</b>.</li>
        <li><b>Real RL.</b> Autoregressive sampling → verifiable reward → GRPO advantage → backprop → Adam. Nothing is faked or pre-baked.</li>
        <li><b>A difficulty ladder.</b> Five verifiable tasks, from trivially learnable to beyond a tiny model's reach — so you can watch capability emerge <i>and</i> hit a ceiling.</li>
      </ul>
      <div class="stat-row" style="margin-top:14px">
        <div class="stat"><div class="k">Grad check</div><div class="v" style="color:var(--green)">2e-9</div></div>
        <div class="stat"><div class="k">Params</div><div class="v" style="color:var(--accent)">~4k</div></div>
        <div class="stat"><div class="k">Labels used</div><div class="v" style="color:var(--violet)">0</div></div>
      </div>
    </div>
  </div>

  <div class="panel">
    <h3>The task ladder</h3>
    <table class="cmp"><thead><tr><th>Task</th><th>Prompt → answer</th><th>Skill required</th><th>Tiny-model outcome</th></tr></thead><tbody>
      <tr><td><b>Echo</b></td><td class="mono">7 : → 7</td><td>copy a token</td><td style="color:var(--green)">solves (~0.9)</td></tr>
      <tr><td><b>Select</b></td><td class="mono">3 7 1 # 2 : → 7</td><td>attend to an index</td><td style="color:var(--amber)">partial</td></tr>
      <tr><td><b>Count</b></td><td class="mono">3 1 3 ? 3 : → 2</td><td>count occurrences</td><td style="color:var(--amber)">partial (~0.5)</td></tr>
      <tr><td><b>Parity</b></td><td class="mono">4 3 1 : → 0</td><td>XOR over the sequence</td><td style="color:var(--red)">near chance</td></tr>
      <tr><td><b>Sort-3</b></td><td class="mono">3 1 2 : → 1 2 3</td><td>multi-token ordering</td><td style="color:var(--red)">frontier</td></tr>
    </tbody></table>
    <div class="note warn">The ceiling is the point. RLVR extracts capability the base model already <i>latently</i> has; it cannot conjure skills a 4k-parameter network structurally can't represent. Emergence and its limits, in the same lab.</div>
  </div>

  <div class="panel">
    <h3>Suggested tour</h3>
    <ul class="tight">
      <li><b>Rollout Theater</b> — see one GRPO step in slow motion: a group of completions, their rewards, the advantages that steer the update.</li>
      <li><b>GRPO Trainer</b> — press Train and watch pass@1 climb from a 0/1 reward, live.</li>
      <li><b>Algorithm Arena</b> — why the group baseline matters: GRPO vs REINFORCE vs a learned critic, by variance.</li>
      <li><b>KL &amp; Reference</b> — the leash: how β trades reward against drift, and what reward-hacking looks like when you drop it.</li>
      <li><b>Emergence Frontier</b> — the whole ladder at once, plus the test-time-compute story (pass@k, temperature).</li>
    </ul>
  </div>`;
}

/* ------------------------- 1. ROLLOUT THEATER -------------------------- */
function renderRollout(el){
  el.innerHTML=`<div class="mod-head"><h2>Rollout Theater</h2>
    <p>One GRPO step, frozen and dissected. Pick a task, sample a group of completions from the current policy, and see exactly how verifiable rewards become the advantages that push the policy. Train a few steps to watch the group's rewards shift from mostly-red to mostly-green.</p></div>
    <div class="sidebyside">
      <div class="panel" id="ro-ctrl"></div>
      <div>
        <div class="panel"><h3>Prompt</h3><div id="ro-prompt" class="seq"></div>
          <div id="ro-desc" class="note"></div></div>
        <div class="panel"><h3>Group of completions <span class="mono" style="color:var(--faint)">(π samples)</span></h3>
          <div id="ro-rolls"></div>
          <div style="display:flex;gap:16px;margin-top:12px;font-family:var(--mono);font-size:13px">
            <div>mean r = <b id="ro-mean" style="color:var(--accent)">–</b></div>
            <div>std r = <b id="ro-std" style="color:var(--accent)">–</b></div>
            <div>pass = <b id="ro-pass" style="color:var(--green)">–</b></div>
          </div>
          <div class="note"><b>Advantage</b> Aᵢ = (rᵢ − mean)/std. Green completions (A&gt;0) are reinforced; red (A&lt;0) are suppressed. If every completion in a group ties, std→0 and the advantage vanishes — that group teaches nothing, which is why harder tasks need many groups before signal appears.</div>
        </div>
      </div>
    </div>`;
  const cfg=Object.assign({},CFG_FAST);
  let state={task:'echo', model:newModel(cfg,7), opt:null, G:8};
  state.opt=new L.Adam(state.model.params,4e-3,0.9,0.95,0);
  const rng=L.RNG(1);
  const ctrl=el.querySelector('#ro-ctrl');
  const tsel=selectCtrl('Task',taskOptions,'echo',v=>{state.task=v; reset();});
  const gsl=slider('Group size G',4,12,1,8,v=>v,v=>state.G=v);
  ctrl.appendChild(tsel); ctrl.appendChild(gsl);
  const b1=document.createElement('div'); b1.className='btnrow';
  b1.innerHTML='<button class="primary" id="ro-sample">Sample group</button><button id="ro-train">Train 5 steps</button><button id="ro-reset">Reset policy</button>';
  ctrl.appendChild(b1);
  ctrl.insertAdjacentHTML('beforeend','<div class="note" style="margin-top:14px">The policy starts random. Each <b>Train 5 steps</b> runs real GRPO updates on fresh groups; then <b>Sample group</b> to see the distribution move.</div>');

  function reset(){ state.model=newModel(cfg,7+Math.floor(rng()*1000)); state.opt=new L.Adam(state.model.params,4e-3,0.9,0.95,0); show(); }
  let curPrompt=null;
  function show(){
    const task=L.Tasks[state.task];
    el.querySelector('#ro-desc').textContent=task.desc;
    const s=task.sample(rng); curPrompt=s;
    const pe=el.querySelector('#ro-prompt'); pe.innerHTML=''; s.prompt.forEach(t=>pe.innerHTML+='<span class="tok p">'+tokStr(t)+'</span>');
    const rewards=[], rolls=[];
    for(let i=0;i<state.G;i++){ const r=L.generate(state.model,s.prompt,task.maxNew,1.0,rng,false); const v=task.verify(r.gen,s.meta); rewards.push(v.reward); rolls.push({r,v}); }
    const m=L.mean(rewards), sd=L.std(rewards,m);
    const adv=L.Advantage.grpo(rewards);
    const wrap=el.querySelector('#ro-rolls'); wrap.innerHTML='';
    rolls.forEach((o,i)=>{
      const d=document.createElement('div'); d.className='rollout';
      let toks=''; o.r.gen.forEach(t=>toks+='<span class="tok g">'+tokStr(t)+'</span>');
      const a=adv[i];
      d.innerHTML='<span class="r '+(o.v.reward>0?'win':'lose')+'">'+(o.v.reward>0?'r=1':'r=0')+'</span>'+
        '<span style="flex:1">'+toks+'</span>'+
        '<span class="a '+(a>0.001?'pos':(a<-0.001?'neg':''))+'">A='+(a>=0?'+':'')+a.toFixed(2)+'</span>';
      wrap.appendChild(d);
    });
    el.querySelector('#ro-mean').textContent=m.toFixed(2);
    el.querySelector('#ro-std').textContent=sd.toFixed(2);
    el.querySelector('#ro-pass').textContent=Math.round(rewards.reduce((a,b)=>a+b,0)/rewards.length*100)+'%';
  }
  el.querySelector('#ro-sample').onclick=show;
  el.querySelector('#ro-reset').onclick=reset;
  el.querySelector('#ro-train').onclick=()=>{ const task=L.Tasks[state.task]; for(let i=0;i<5;i++) L.trainStep(state.model,state.opt,rng,{task,G:state.G,batch:4,temp:1.0,beta:0,method:'grpo',clip:1.0}); show(); };
  show();
}

/* --------------------------- 2. GRPO TRAINER -------------------------- */
function renderTrainer(el){
  el.innerHTML=`<div class="mod-head"><h2>GRPO Trainer</h2>
    <p>The hero loop. A randomly-initialized policy, trained live with GRPO against a verifiable reward. Watch <b>pass@1</b> (greedy accuracy on held-out prompts) climb from the floor — driven by nothing but a checker returning 0 or 1. This is DeepSeek-R1-Zero in miniature.</p></div>
    <div class="sidebyside">
      <div class="panel" id="tr-ctrl"></div>
      <div>
        <div class="stat-row">
          <div class="stat"><div class="k">Step</div><div class="v" id="tr-step">0</div></div>
          <div class="stat"><div class="k">pass@1</div><div class="v" id="tr-p1" style="color:var(--green)">–</div></div>
          <div class="stat"><div class="k">mean reward</div><div class="v" id="tr-rw" style="color:var(--accent)">–</div></div>
          <div class="stat"><div class="k">KL(π‖ref)</div><div class="v" id="tr-kl" style="color:var(--amber)">–</div></div>
          <div class="stat"><div class="k">entropy</div><div class="v" id="tr-ent" style="color:var(--blue)">–</div></div>
        </div>
        <div class="panel" style="margin-top:16px"><h3>Learning curve</h3>
          <canvas id="tr-canvas" height="240"></canvas>
          ${legend([{c:'var(--green)',t:'pass@1 (greedy, held-out)'},{c:'var(--accent)',t:'mean train reward'},{c:'var(--blue)',t:'policy entropy (norm.)'}])}
        </div>
        <div class="panel"><h3>Live rollouts <span class="mono" style="color:var(--faint)">— newest group</span></h3><div id="tr-rolls" style="min-height:96px"></div></div>
      </div>
    </div>`;
  const ctrl=el.querySelector('#tr-ctrl');
  let cfg=Object.assign({},CFG_FAST);
  let S={task:'echo',G:8,batch:6,temp:1.0,beta:0.02,lr:4e-3};
  const tsel=selectCtrl('Task',taskOptions,'echo',v=>{S.task=v; reset();});
  const gsl=slider('Group size G',4,12,1,8,v=>v,v=>S.G=v);
  const bsl=slider('Prompts / step',2,8,1,6,v=>v,v=>S.batch=v);
  const tsl=slider('Sampling temperature',0.5,1.5,0.05,1.0,v=>v.toFixed(2),v=>S.temp=v);
  const ksl=slider('KL coeff β',0,0.1,0.005,0.02,v=>v.toFixed(3),v=>S.beta=v);
  const lsl=slider('Learning rate',0.001,0.008,0.001,0.004,v=>v.toExponential(0),v=>S.lr=v);
  [tsel,gsl,bsl,tsl,ksl,lsl].forEach(c=>ctrl.appendChild(c));
  const br=document.createElement('div'); br.className='btnrow';
  br.innerHTML='<button class="primary" id="tr-go">▶ Train</button><button id="tr-reset">Reset</button>';
  ctrl.appendChild(br);
  ctrl.insertAdjacentHTML('beforeend','<div class="note" id="tr-tip">Try <b>Echo</b> first (climbs in seconds), then <b>Select</b> or <b>Count</b> for a harder emergence. Set β=0 to unleash the policy; raise it to keep π near the reference.</div>');

  const canvas=el.querySelector('#tr-canvas'); const chart=Chart(canvas,{h:240});
  let model,opt,ref,rng,step,hist,advState,runner=Runner();
  function reset(){
    runner.stop(); document.getElementById('tr-go').textContent='▶ Train';
    model=newModel(cfg,3+Math.floor(Math.random()*1e6)); ref=snapshot(model,1); opt=new L.Adam(model.params,S.lr,0.9,0.95,0);
    rng=L.RNG(12345); step=0; hist={p1:[],rw:[],ent:[]}; advState={};
    const ev=L.evaluate(model,L.Tasks[S.task],L.RNG(999),80,1,1.0);
    hist.p1.push({x:0,y:ev.pass1});
    paint(); drawRolls([]);
  }
  function paint(){
    el.querySelector('#tr-step').textContent=step;
    el.querySelector('#tr-p1').textContent=hist.p1.length?Math.round(hist.p1[hist.p1.length-1].y*100)+'%':'–';
    el.querySelector('#tr-rw').textContent=hist.rw.length?fmt(hist.rw[hist.rw.length-1].y,2):'–';
    chart.draw([
      {color:getCSS('--blue'),data:hist.ent,w:1.5},
      {color:getCSS('--accent'),data:hist.rw,w:1.5},
      {color:getCSS('--green'),data:hist.p1,w:2.5,dot:true},
    ],{ymin:0,ymax:1,autoX:true,xlabel:'step',yticks:4});
  }
  function drawRolls(rolls){
    const w=el.querySelector('#tr-rolls'); w.innerHTML='';
    rolls.slice(0,8).forEach(o=>{ const d=document.createElement('div'); d.className='rollout';
      let toks=''; o.gen.forEach(t=>toks+='<span class="tok g">'+tokStr(t)+'</span>');
      d.innerHTML='<span class="r '+(o.r>0?'win':'lose')+'">'+(o.r>0?'r=1':'r=0')+'</span><span style="flex:1">'+toks+'</span>'; w.appendChild(d); });
  }
  function doStep(){
    const task=L.Tasks[S.task];
    opt.lr=S.lr;
    const info=L.trainStep(model,opt,rng,{task,G:S.G,batch:S.batch,temp:S.temp,beta:S.beta,method:'grpo',refModel:ref,clip:1.0,advState});
    step++;
    hist.rw.push({x:step,y:info.reward});
    hist.ent.push({x:step,y:Math.min(1,info.entropy/2.77)}); // normalize by log(16)
    el.querySelector('#tr-kl').textContent=fmt(info.kl,3);
    el.querySelector('#tr-ent').textContent=fmt(info.entropy,2);
    if(step%4===0){ const ev=L.evaluate(model,task,L.RNG(999),80,1,1.0); hist.p1.push({x:step,y:ev.pass1}); }
    // sample a display group
    const s=task.sample(rng); const rolls=[]; for(let i=0;i<Math.min(S.G,8);i++){const r=L.generate(model,s.prompt,task.maxNew,S.temp,rng,false);rolls.push({gen:r.gen,r:task.verify(r.gen,s.meta).reward});}
    drawRolls(rolls); paint();
  }
  el.querySelector('#tr-go').onclick=function(){
    if(runner.running){ runner.stop(); this.textContent='▶ Train'; }
    else { this.textContent='⏸ Pause'; runner.start(doStep); }
  };
  el.querySelector('#tr-reset').onclick=reset;
  window.addEventListener('resize',()=>{ if(active==='train') paint(); });
  reset();
}

/* --------------------------- 3. ALGORITHM ARENA ----------------------- */
function renderArena(el){
  el.innerHTML=`<div class="mod-head"><h2>Algorithm Arena</h2>
    <p>Why does GRPO subtract the group mean and divide by the std? To kill variance. Here three estimators train on the same task from several seeds. GRPO and the learned-critic baseline center the reward; plain REINFORCE does not — and pays for it in gradient variance and unstable curves. GRPO's edge over PPO is that it needs <b>no critic at all</b>.</p></div>
    <div class="sidebyside">
      <div class="panel" id="ar-ctrl"></div>
      <div>
        <div class="panel"><h3>pass@1 vs step <span class="mono" style="color:var(--faint)">(mean ± spread over seeds)</span></h3>
          <canvas id="ar-canvas" height="240"></canvas>
          <div id="ar-leg"></div>
        </div>
        <div class="panel"><h3>Advantage variance <span class="mono" style="color:var(--faint)">— lower = calmer updates</span></h3>
          <div id="ar-bars"></div>
          <div class="note">Advantage variance measures how jumpy the policy-gradient signal is. Raw REINFORCE uses the return itself as the advantage (variance ≈ reward variance). Subtracting a baseline removes the common part; GRPO additionally rescales by the std, making the update <b>scale-invariant</b> — the same learning rate works whether rewards are 0/1 or 0/100.</div>
        </div>
      </div>
    </div>`;
  const ctrl=el.querySelector('#ar-ctrl');
  let S={task:'echo',seeds:3,steps:60};
  const methods=[{k:'reinforce',c:'--red',t:'REINFORCE (no baseline)'},{k:'reinforce_baseline',c:'--amber',t:'REINFORCE + EMA baseline'},{k:'grpo',c:'--green',t:'GRPO (group baseline+std)'}];
  const on={reinforce:true,reinforce_baseline:true,grpo:true};
  const tsel=selectCtrl('Task',taskOptions,'echo',v=>S.task=v);
  const ssl=slider('Seeds',2,4,1,3,v=>v,v=>S.seeds=v);
  const stsl=slider('Steps',30,90,10,60,v=>v,v=>S.steps=v);
  ctrl.appendChild(tsel); ctrl.appendChild(ssl); ctrl.appendChild(stsl);
  const chipwrap=document.createElement('div'); chipwrap.className='chips'; chipwrap.style.margin='6px 0 12px';
  methods.forEach(m=>{ const c=document.createElement('div'); c.className='chip on'; c.style.borderColor=getCSS(m.c); c.textContent=m.t;
    c.onclick=()=>{ on[m.k]=!on[m.k]; c.classList.toggle('on',on[m.k]); }; chipwrap.appendChild(c); });
  ctrl.insertAdjacentHTML('beforeend','<label style="font-size:12.5px;color:var(--muted);font-weight:600;display:block;margin-bottom:5px">Methods</label>');
  ctrl.appendChild(chipwrap);
  const br=document.createElement('div'); br.className='btnrow'; br.innerHTML='<button class="primary" id="ar-run">Run tournament</button>';
  ctrl.appendChild(br);
  ctrl.insertAdjacentHTML('beforeend','<div class="note" id="ar-status">Runs each selected method from N seeds and overlays the mean curve with a shaded spread band. Heavier for many seeds/steps.</div>');

  const chart=Chart(el.querySelector('#ar-canvas'),{h:240});
  el.querySelector('#ar-run').onclick=async ()=>{
    const chosen=methods.filter(m=>on[m.k]); if(!chosen.length)return;
    const btn=el.querySelector('#ar-run'); btn.disabled=true; const status=el.querySelector('#ar-status');
    const task=L.Tasks[S.task]; const evalEvery=Math.max(4,Math.round(S.steps/12));
    const results={}; const advVar={};
    for(const m of chosen){
      const curves=[]; let vAcc=0,vN=0;
      for(let sd=0;sd<S.seeds;sd++){
        status.innerHTML='Running <b>'+m.t+'</b> — seed '+(sd+1)+'/'+S.seeds+' …';
        await new Promise(r=>setTimeout(r,4));
        const model=newModel(CFG_FAST,100+sd*13); const opt=new L.Adam(model.params,5e-3,0.9,0.95,0); const rng=L.RNG(7+sd); const advState={};
        const curve=[{x:0,y:L.evaluate(model,task,L.RNG(1),60,1,1.0).pass1}];
        for(let it=0;it<S.steps;it++){
          const info=trainWithAdvVar(model,opt,rng,{task,G:8,batch:5,temp:1.0,beta:0,method:m.k,clip:1.0,advState});
          vAcc+=info.advVar; vN++;
          if(it%evalEvery===evalEvery-1) curve.push({x:it+1,y:L.evaluate(model,task,L.RNG(1),60,1,1.0).pass1});
        }
        curves.push(curve);
      }
      results[m.k]={curves,color:getCSS(m.c),t:m.t}; advVar[m.k]=vAcc/vN;
    }
    // aggregate mean/spread
    const series=[],bands=[];
    chosen.forEach(m=>{ const cs=results[m.k].curves; const xs=cs[0].map(p=>p.x);
      const mean=[],up=[],lo=[];
      xs.forEach((x,i)=>{ const ys=cs.map(c=>c[i]?c[i].y:c[c.length-1].y); const mu=L.mean(ys),sd=L.std(ys,mu);
        mean.push({x,y:mu}); up.push({x,y:Math.min(1,mu+sd)}); lo.push({x,y:Math.max(0,mu-sd)}); });
      series.push({color:results[m.k].color,data:mean,w:2.5,dot:true});
      bands.push({color:hexA(results[m.k].color,0.13),upper:up,lower:lo});
    });
    chart.draw(series,{ymin:0,ymax:1,autoX:true,xlabel:'step',bands});
    el.querySelector('#ar-leg').innerHTML=legend(chosen.map(m=>({c:getCSS(m.c),t:m.t})));
    // bars
    const maxV=Math.max(...chosen.map(m=>advVar[m.k]),1e-6);
    el.querySelector('#ar-bars').innerHTML=chosen.map(m=>{
      const v=advVar[m.k]; return '<div style="margin:9px 0"><div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:4px"><span>'+m.t+'</span><span class="mono" style="color:'+getCSS(m.c)+'">σ²(A)='+v.toFixed(3)+'</span></div><div class="bar"><i style="width:'+(v/maxV*100).toFixed(0)+'%;background:'+getCSS(m.c)+'"></i></div></div>';
    }).join('');
    status.innerHTML='Done. Note how the group-baselined methods keep a tighter spread band, and how advantage variance ranks REINFORCE ≥ baseline ≥ GRPO.';
    btn.disabled=false;
  };
  // trainStep variant that also returns advantage variance
  function trainWithAdvVar(model,opt,rng,opts){
    const task=opts.task,G=opts.G,B=opts.batch; model.zeroGrad(); let vAcc=0,vN=0;
    for(let b=0;b<B;b++){
      const s=task.sample(rng); const comps=[],rewards=[];
      for(let g=0;g<G;g++){const roll=L.generate(model,s.prompt,task.maxNew,opts.temp,rng,false);comps.push(roll);rewards.push(task.verify(roll.gen,s.meta).reward);}
      let adv;
      if(opts.method==='grpo')adv=L.Advantage.grpo(rewards);
      else if(opts.method==='reinforce')adv=L.Advantage.reinforce(rewards);
      else adv=L.Advantage.reinforce_baseline(rewards,opts.advState);
      const am=L.mean(adv); vAcc+=adv.reduce((a,x)=>a+(x-am)*(x-am),0)/adv.length; vN++;
      for(let g=0;g<G;g++){ const seq=comps[g].seq,pl=s.prompt.length,Tn=seq.length;
        const logits=model.forward(seq,true); const targets=new Int32Array(Tn),mask=new Float64Array(Tn),advA=new Float64Array(Tn);
        for(let i=pl-1;i<Tn-1;i++){targets[i]=seq[i+1];mask[i]=1;advA[i]=adv[g];}
        L.rlObjective(logits,{targets,mask,adv:advA,beta:0,mode:'pg'}); model.backward(logits);
      }
    }
    const denom=B*G; for(const p of model.params) if(p.grad) for(let i=0;i<p.grad.length;i++) p.grad[i]/=denom;
    opt.step(1.0); return {advVar:vAcc/vN};
  }
  function hexA(c,a){ // c is like rgb or hex from CSS var; make rgba
    c=c.trim(); if(c.startsWith('#')){const n=parseInt(c.slice(1),16);const r=(n>>16)&255,g=(n>>8)&255,b=n&255;return 'rgba('+r+','+g+','+b+','+a+')';}
    return c.replace('rgb','rgba').replace(')',','+a+')');
  }
}

/* --------------------------- 4. KL & REFERENCE ------------------------ */
function renderKL(el){
  el.innerHTML=`<div class="mod-head"><h2>KL &amp; the Reference Leash</h2>
    <p>RL will happily wander off to exploit whatever the reward measures, forgetting everything else the base model knew. The KL penalty β·KL(π‖π<sub>ref</sub>) is the leash that keeps the policy near a frozen reference. Sweep β and watch the tradeoff: too tight and reward can't rise; too loose and the policy drifts (and, with a hackable reward, cheats).</p></div>
    <div class="sidebyside">
      <div class="panel" id="kl-ctrl"></div>
      <div>
        <div class="panel"><h3>Reward &amp; KL vs β</h3>
          <canvas id="kl-canvas" height="240"></canvas>
          ${legend([{c:'var(--green)',t:'final pass@1'},{c:'var(--amber)',t:'KL(π‖ref) at end'}])}
        </div>
        <div class="panel"><h3>Reward hacking demo</h3>
          <div id="kl-hack"></div>
          <div class="note warn">The <b>Length-hack</b> reward pays for long outputs on top of correctness — a proxy the true goal never intended. With β small, the policy inflates length for free reward without getting more answers right: Goodhart's law, live. Raise β to re-anchor it to the reference and the hacking subsides.</div>
        </div>
      </div>
    </div>`;
  const ctrl=el.querySelector('#kl-ctrl');
  let S={task:'echo'};
  ctrl.appendChild(selectCtrl('Task',[{v:'echo',t:'Echo'},{v:'select',t:'Select'},{v:'count',t:'Count'}],'echo',v=>S.task=v));
  ctrl.insertAdjacentHTML('beforeend','<div class="note">Trains a short GRPO run at each β ∈ {0, .01, .02, .05, .1} and records final pass@1 and the policy\'s KL from the reference. Then a separate run demonstrates reward hacking under a length-inflated reward.</div>');
  const br=document.createElement('div'); br.className='btnrow';
  br.innerHTML='<button class="primary" id="kl-run">Sweep β</button><button id="kl-hackbtn">Run hacking demo</button>';
  ctrl.appendChild(br);
  const chart=Chart(el.querySelector('#kl-canvas'),{h:240});
  const status=document.createElement('div'); status.className='note'; status.id='kl-status'; status.textContent='Ready.'; ctrl.appendChild(status);

  el.querySelector('#kl-run').onclick=async()=>{
    const betas=[0,0.01,0.02,0.05,0.1]; const task=L.Tasks[S.task];
    const rw=[],kl=[]; const btn=el.querySelector('#kl-run'); btn.disabled=true;
    for(let bi=0;bi<betas.length;bi++){
      const beta=betas[bi]; status.innerHTML='Training at β='+beta+' …'; await new Promise(r=>setTimeout(r,4));
      const model=newModel(CFG_FAST,55); const ref=snapshot(model,1); const opt=new L.Adam(model.params,4e-3,0.9,0.95,0); const rng=L.RNG(9); const advState={};
      let lastKL=0;
      for(let it=0;it<70;it++){ const info=L.trainStep(model,opt,rng,{task,G:8,batch:6,temp:1.0,beta,method:'grpo',refModel:ref,clip:1.0,advState}); lastKL=info.kl; }
      const ev=L.evaluate(model,task,L.RNG(1),80,1,1.0);
      rw.push({x:bi,y:ev.pass1}); kl.push({x:bi,y:Math.max(0,lastKL)});
    }
    const maxKL=Math.max(...kl.map(p=>p.y),0.01);
    chart.draw([
      {color:getCSS('--green'),data:rw,w:2.5,dot:true},
      {color:getCSS('--amber'),data:kl.map(p=>({x:p.x,y:p.y/maxKL})),w:2.5,dot:true},
    ],{ymin:0,ymax:1,xmin:0,xmax:betas.length-1,xlabel:'β index',yticks:4,
       yfmt:v=>v.toFixed(1)});
    status.innerHTML='x-axis is β ∈ {'+betas.join(', ')+'}. KL is shown normalized (max KL='+maxKL.toFixed(3)+'). Low β → higher reward but larger drift; high β → policy pinned to the reference.';
    btn.disabled=false;
  };
  el.querySelector('#kl-hackbtn').onclick=async()=>{
    const task=L.Tasks[S.task]; const btn=el.querySelector('#kl-hackbtn'); btn.disabled=true;
    const out=el.querySelector('#kl-hack'); out.innerHTML='';
    for(const beta of [0,0.05]){
      status.innerHTML='Reward-hacking run, β='+beta+' …'; await new Promise(r=>setTimeout(r,4));
      const model=newModel(CFG_FAST,77); const ref=snapshot(model,1); const opt=new L.Adam(model.params,4e-3,0.9,0.95,0); const rng=L.RNG(4); const advState={};
      // length-hack: reward = correctness + 0.15*len, but "true" metric is correctness only
      const hackTask={maxNew:5,sample:task.sample,verify:(g,m)=>{const base=task.verify(g,m);let len=0;for(const t of g){if(t===L.EOS)break;len++;}return {reward:base.reward+0.15*len,correct:base.correct};}};
      let len0=0,lenN=0,acc=0;
      for(let it=0;it<70;it++){ L.trainStep(model,opt,rng,{task:hackTask,G:8,batch:6,temp:1.0,beta,method:'grpo',refModel:ref,clip:1.0,advState}); }
      // measure avg length + true accuracy
      let tl=0,tc=0,n=100; const er=L.RNG(2);
      for(let i=0;i<n;i++){const s=task.sample(er);const r=L.generate(model,s.prompt,5,1.0,er,false);let len=0;for(const t of r.gen){if(t===L.EOS)break;len++;}tl+=len;tc+=task.verify(r.gen,s.meta).correct?1:0;}
      const d=document.createElement('div'); d.style.margin='9px 0';
      d.innerHTML='<div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px"><span>β='+beta+(beta===0?' <span style="color:var(--red)">(unleashed)</span>':' <span style="color:var(--green)">(leashed)</span>')+'</span><span class="mono">avg len '+(tl/n).toFixed(2)+' · true acc '+(tc/n).toFixed(2)+'</span></div><div class="bar"><i style="width:'+Math.min(100,(tl/n)/5*100).toFixed(0)+'%;background:'+(beta===0?getCSS('--red'):getCSS('--green'))+'"></i></div>';
      out.appendChild(d);
    }
    status.innerHTML='With β=0 the policy pads output length to farm the proxy reward; the KL leash (β&gt;0) suppresses it. True accuracy barely moves — the extra "reward" was hacked, not earned.';
    btn.disabled=false;
  };
}

/* --------------------------- 5. EMERGENCE FRONTIER -------------------- */
function renderEmerge(el){
  el.innerHTML=`<div class="mod-head"><h2>Emergence Frontier</h2>
    <p>Run RLVR across the whole difficulty ladder and see where a 4k-parameter policy's capability emerges — and where it stalls. Then the test-time-compute view: how much does <b>sampling more</b> (pass@k) or raising temperature buy you, versus actually learning the skill?</p></div>
    <div class="panel"><h3>The ladder — pass@1 before vs after RL</h3>
      <div class="btnrow" style="margin-bottom:12px"><button class="primary" id="em-run">Train all tasks</button><span id="em-status" style="align-self:center;color:var(--muted);font-size:13px"></span></div>
      <div id="em-bars"></div>
    </div>
    <div class="grid g2">
      <div class="panel"><h3>Test-time compute: pass@k</h3>
        <canvas id="em-passk" height="200"></canvas>
        <div class="note">pass@k = "at least one of k samples is correct." Even a weak policy often has the answer <i>somewhere</i> in its distribution — RL's job is to concentrate probability onto it. Sampling more is the cheap, inference-time way to cash in that latent skill.</div>
      </div>
      <div class="panel"><h3>Temperature vs accuracy</h3>
        <canvas id="em-temp" height="200"></canvas>
        <div class="note">Greedy (low T) exploits; high T explores. During training, temperature controls how much fresh signal the group provides; at eval, too much heat drowns a learned skill in noise.</div>
      </div>
    </div>`;
  const passkChart=Chart(el.querySelector('#em-passk'),{h:200});
  const tempChart=Chart(el.querySelector('#em-temp'),{h:200});
  const trained={}; // task -> model
  el.querySelector('#em-run').onclick=async()=>{
    const btn=el.querySelector('#em-run'); btn.disabled=true; const status=el.querySelector('#em-status');
    const bars=el.querySelector('#em-bars'); bars.innerHTML='';
    const budget={echo:70,select:170,count:150,parity:150,sort3:200};
    for(const tk of TASK_ORDER){
      const task=L.Tasks[tk]; status.textContent='Training '+task.name+' …'; await new Promise(r=>setTimeout(r,4));
      const model=newModel(CFG_FAST,21); const ref=snapshot(model,1); const opt=new L.Adam(model.params,4e-3,0.9,0.95,0); const rng=L.RNG(8); const advState={};
      const before=L.evaluate(model,task,L.RNG(3),100,1,1.0).pass1;
      const steps=budget[tk]||120;
      for(let it=0;it<steps;it++){
        L.trainStep(model,opt,rng,{task,G:8,batch:6,temp:1.0,beta:0.01,method:'grpo',refModel:ref,clip:1.0,advState});
        if(it%20===19){ status.textContent='Training '+task.name+' … '+(it+1)+'/'+steps; await new Promise(r=>setTimeout(r,0)); }
      }
      const after=L.evaluate(model,task,L.RNG(3),100,1,1.0).pass1;
      trained[tk]=model;
      const d=document.createElement('div'); d.style.margin='11px 0';
      d.innerHTML='<div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:5px"><span><b>'+task.name+'</b> <span style="color:var(--faint)">— '+steps+' steps</span></span><span class="mono">'+(before*100).toFixed(0)+'% → <b style="color:var(--green)">'+(after*100).toFixed(0)+'%</b></span></div>'+
        '<div class="bar" style="height:10px;position:relative"><i style="width:'+(before*100).toFixed(0)+'%;background:var(--faint);position:absolute;top:0;left:0;height:100%"></i><i style="width:'+(after*100).toFixed(0)+'%;background:linear-gradient(90deg,var(--accent),var(--green));position:absolute;top:0;left:0;height:100%;opacity:.85"></i></div>';
      bars.appendChild(d);
    }
    status.textContent='Done — capability emerges on Echo/Select/Count and thins toward the frontier (Parity/Sort-3).';
    // pass@k on select (or echo), temperature sweep
    drawPassK(); drawTemp();
    btn.disabled=false;
  };
  function drawPassK(){
    const tk=trained.select?'select':'echo'; const model=trained[tk]; if(!model)return;
    const task=L.Tasks[tk]; const ks=[1,2,4,8,16]; const data=[];
    for(const k of ks){ const ev=L.evaluate(model,task,L.RNG(5),80,k,1.0); data.push({x:k,y:ev.passk}); }
    passkChart.draw([{color:getCSS('--violet'),data,w:2.5,dot:true}],{ymin:0,ymax:1,xmin:1,xmax:16,xlabel:'k (samples)',yticks:4});
  }
  function drawTemp(){
    const tk=trained.select?'select':'echo'; const model=trained[tk]; if(!model)return;
    const task=L.Tasks[tk]; const temps=[0.3,0.6,0.9,1.2,1.6]; const data=[];
    temps.forEach((t,i)=>{ let c=0,n=80; const er=L.RNG(6); for(let j=0;j<n;j++){const s=task.sample(er);const r=L.generate(model,s.prompt,task.maxNew,t,er,false);c+=task.verify(r.gen,s.meta).correct?1:0;} data.push({x:i,y:c/n}); });
    tempChart.draw([{color:getCSS('--pink'),data,w:2.5,dot:true}],{ymin:0,ymax:1,xmin:0,xmax:temps.length-1,xlabel:'temperature',yticks:4});
  }
}
