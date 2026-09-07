/* GRPO-Zero Lab engine — reverse-mode matrix autograd + tiny causal transformer
   + Countdown-lite verifiable task + GRPO trainer. Runs in Node and browser. */
(function (global) {
'use strict';

// ---------- RNG (seedable) ----------
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
let RAND = mulberry32(12345);
function setSeed(s){RAND = mulberry32(s>>>0);}
function rand(){return RAND();}
function randn(){ // Box-Muller
  let u=0,v=0; while(u===0)u=rand(); while(v===0)v=rand();
  return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);
}
function randint(n){return Math.floor(rand()*n);}

// ---------- Tensor autograd (row-major Float64Array) ----------
let TAPE = null; // when non-null, ops push nodes
function tape(){ return TAPE; }
class T {
  constructor(rows, cols, data){
    this.r = rows; this.c = cols;
    this.data = data || new Float64Array(rows*cols);
    this.grad = null;      // lazily allocated Float64Array
    this._bw = null;       // backward closure
    this._id = T._n++;
  }
  static _n = 0;
  ensureGrad(){ if(!this.grad) this.grad = new Float64Array(this.r*this.c); return this.grad; }
}
// registry helper: record node for backward
function reg(out, bw){ if(TAPE){ out._bw = bw; TAPE.push(out);} return out; }

// param constructor (marks as leaf we optimize)
function param(rows, cols, scale){
  const t = new T(rows, cols);
  if(scale===undefined) scale = 1;
  for(let i=0;i<t.data.length;i++) t.data[i] = randn()*scale;
  t.isParam = true;
  return t;
}

// C = A(m x k) · B(k x n)
function matmul(A,B){
  const m=A.r,k=A.c,n=B.c;
  const out=new T(m,n);
  const a=A.data,b=B.data,o=out.data;
  for(let i=0;i<m;i++){
    const ai=i*k, oi=i*n;
    for(let p=0;p<k;p++){
      const av=a[ai+p]; if(av===0) continue;
      const bp=p*n;
      for(let j=0;j<n;j++){ o[oi+j]+=av*b[bp+j]; }
    }
  }
  return reg(out, ()=>{
    const go=out.grad; if(!go) return;
    const ga=A.ensureGrad(), gb=B.ensureGrad();
    // dA = go · Bᵀ  ;  dB = Aᵀ · go
    for(let i=0;i<m;i++){
      const oi=i*n, ai=i*k;
      for(let p=0;p<k;p++){
        const bp=p*n; let s=0;
        for(let j=0;j<n;j++){ s+=go[oi+j]*b[bp+j]; }
        ga[ai+p]+=s;
      }
    }
    for(let p=0;p<k;p++){
      const bp=p*n;
      for(let i=0;i<m;i++){
        const av=a[i*k+p]; if(av===0) continue;
        const oi=i*n;
        for(let j=0;j<n;j++){ gb[bp+j]+=av*go[oi+j]; }
      }
    }
  });
}
// C = A(m x k) · Bᵀ  where B is (n x k)  -> (m x n)
function matmulNT(A,B){
  const m=A.r,k=A.c,n=B.r;
  const out=new T(m,n);
  const a=A.data,b=B.data,o=out.data;
  for(let i=0;i<m;i++){ const ai=i*k, oi=i*n;
    for(let j=0;j<n;j++){ const bj=j*k; let s=0;
      for(let p=0;p<k;p++) s+=a[ai+p]*b[bj+p];
      o[oi+j]=s;
    }}
  return reg(out, ()=>{
    const go=out.grad; if(!go) return;
    const ga=A.ensureGrad(), gb=B.ensureGrad();
    for(let i=0;i<m;i++){ const ai=i*k, oi=i*n;
      for(let j=0;j<n;j++){ const g=go[oi+j]; if(g===0) continue; const bj=j*k;
        for(let p=0;p<k;p++){ ga[ai+p]+=g*b[bj+p]; gb[bj+p]+=g*a[ai+p]; }
      }}
  });
}
// add bias row vector b(1 x n) to each row of A(m x n)
function addRow(A,b){
  const m=A.r,n=A.c; const out=new T(m,n);
  for(let i=0;i<m;i++) for(let j=0;j<n;j++) out.data[i*n+j]=A.data[i*n+j]+b.data[j];
  return reg(out, ()=>{
    const go=out.grad; if(!go) return;
    const ga=A.ensureGrad(), gb=b.ensureGrad();
    for(let i=0;i<m;i++) for(let j=0;j<n;j++){ ga[i*n+j]+=go[i*n+j]; gb[j]+=go[i*n+j]; }
  });
}
function addT(A,B){ // elementwise same shape
  const out=new T(A.r,A.c);
  for(let i=0;i<A.data.length;i++) out.data[i]=A.data[i]+B.data[i];
  return reg(out, ()=>{ const go=out.grad; if(!go) return;
    const ga=A.ensureGrad(), gb=B.ensureGrad();
    for(let i=0;i<go.length;i++){ ga[i]+=go[i]; gb[i]+=go[i]; }});
}
function gelu(A){
  const out=new T(A.r,A.c); const c=Math.sqrt(2/Math.PI);
  for(let i=0;i<A.data.length;i++){ const x=A.data[i];
    out.data[i]=0.5*x*(1+Math.tanh(c*(x+0.044715*x*x*x))); }
  return reg(out, ()=>{ const go=out.grad; if(!go) return; const ga=A.ensureGrad();
    for(let i=0;i<A.data.length;i++){ const x=A.data[i];
      const t=Math.tanh(c*(x+0.044715*x*x*x));
      const dt=c*(1+3*0.044715*x*x)*(1-t*t);
      const d=0.5*(1+t)+0.5*x*dt; ga[i]+=go[i]*d; }});
}
function layernorm(A,g,b){ // per-row LN with gain g(1xn), bias b(1xn)
  const m=A.r,n=A.c; const out=new T(m,n);
  const mean=new Float64Array(m), inv=new Float64Array(m);
  for(let i=0;i<m;i++){ let mu=0; for(let j=0;j<n;j++) mu+=A.data[i*n+j]; mu/=n; mean[i]=mu;
    let v=0; for(let j=0;j<n;j++){ const d=A.data[i*n+j]-mu; v+=d*d;} v/=n;
    const iv=1/Math.sqrt(v+1e-5); inv[i]=iv;
    for(let j=0;j<n;j++){ out.data[i*n+j]=((A.data[i*n+j]-mu)*iv)*g.data[j]+b.data[j]; }}
  return reg(out, ()=>{ const go=out.grad; if(!go) return;
    const ga=A.ensureGrad(), gg=g.ensureGrad(), gb=b.ensureGrad();
    for(let i=0;i<m;i++){ const mu=mean[i], iv=inv[i];
      // xhat
      let sum_dy=0, sum_dy_xhat=0;
      const xhat=new Float64Array(n), dy=new Float64Array(n);
      for(let j=0;j<n;j++){ const xh=(A.data[i*n+j]-mu)*iv; xhat[j]=xh;
        const d=go[i*n+j]; gg[j]+=d*xh; gb[j]+=d; const dyj=d*g.data[j]; dy[j]=dyj;
        sum_dy+=dyj; sum_dy_xhat+=dyj*xh; }
      for(let j=0;j<n;j++){ ga[i*n+j]+= iv*(dy[j]-sum_dy/n - xhat[j]*sum_dy_xhat/n); }
    }});
}
// causal single-head self attention. X: (S x d). Wq,Wk,Wv,Wo: (d x d). returns (S x d)
function attention(X, Wq,Wk,Wv,Wo){
  const S=X.r, d=X.c;
  const Q=matmul(X,Wq), K=matmul(X,Wk), V=matmul(X,Wv);
  const scale=1/Math.sqrt(d);
  const scores=matmulNT(Q,K); // S x S
  // masked softmax (causal) with scale, as a fused op for correct grads
  const P=new T(S,S);
  for(let i=0;i<S;i++){ let mx=-1e30;
    for(let j=0;j<=i;j++){ const s=scores.data[i*S+j]*scale; if(s>mx)mx=s; }
    let z=0; for(let j=0;j<=i;j++){ const e=Math.exp(scores.data[i*S+j]*scale-mx); P.data[i*S+j]=e; z+=e; }
    for(let j=0;j<=i;j++) P.data[i*S+j]/=z; }
  reg(P, ()=>{ const gp=P.grad; if(!gp) return; const gs=scores.ensureGrad();
    for(let i=0;i<S;i++){ let dot=0; for(let j=0;j<=i;j++) dot+=gp[i*S+j]*P.data[i*S+j];
      for(let j=0;j<=i;j++){ gs[i*S+j]+= P.data[i*S+j]*(gp[i*S+j]-dot)*scale; } }});
  const ctx=matmul(P,V); // S x d
  return matmul(ctx,Wo);
}

// gather rows of E(V x d) by ids -> (len x d)
function embed(E, ids){
  const len=ids.length, d=E.c; const out=new T(len,d);
  for(let i=0;i<len;i++){ const row=ids[i]*d; for(let j=0;j<d;j++) out.data[i*d+j]=E.data[row+j]; }
  return reg(out, ()=>{ const go=out.grad; if(!go) return; const ge=E.ensureGrad();
    for(let i=0;i<len;i++){ const row=ids[i]*d; for(let j=0;j<d;j++) ge[row+j]+=go[i*d+j]; }});
}

// ---------- Model ----------
class Model {
  constructor(cfg){
    this.cfg=cfg; const {vocab,d,layers,maxlen}=cfg;
    const s=0.02;
    this.tok=param(vocab,d,s);
    this.pos=param(maxlen,d,s);
    this.blocks=[];
    for(let l=0;l<layers;l++){
      this.blocks.push({
        ln1g:ones(d), ln1b:zeros(d),
        Wq:param(d,d,s),Wk:param(d,d,s),Wv:param(d,d,s),Wo:param(d,d,s),
        ln2g:ones(d), ln2b:zeros(d),
        W1:param(d,4*d,s),b1:zeros(4*d),W2:param(4*d,d,s),b2:zeros(d),
      });
    }
    this.lnfg=ones(d); this.lnfb=zeros(d);
    this.head=param(vocab,d,s); // logits = h · headᵀ (untied)
    this.hb=zeros(vocab);
    this.params=this.collect();
  }
  collect(){
    const p=[this.tok,this.pos,this.lnfg,this.lnfb,this.head,this.hb];
    for(const b of this.blocks) p.push(b.ln1g,b.ln1b,b.Wq,b.Wk,b.Wv,b.Wo,b.ln2g,b.ln2b,b.W1,b.b1,b.W2,b.b2);
    return p;
  }
  // forward over token id array -> logits T (len x vocab)
  forward(ids){
    const d=this.cfg.d, len=ids.length;
    let h=embed(this.tok, ids);
    // add positional
    const pe=new T(len,d);
    for(let i=0;i<len;i++) for(let j=0;j<d;j++) pe.data[i*d+j]=this.pos.data[i*d+j];
    reg(pe, ()=>{ const g=pe.grad; if(!g) return; const gp=this.pos.ensureGrad();
      for(let i=0;i<len;i++) for(let j=0;j<d;j++) gp[i*d+j]+=g[i*d+j]; });
    h=addT(h,pe);
    for(const b of this.blocks){
      const a=attention(layernorm(h,b.ln1g,b.ln1b), b.Wq,b.Wk,b.Wv,b.Wo);
      h=addT(h,a);
      const m=matmul(gelu(addRow(matmul(layernorm(h,b.ln2g,b.ln2b),b.W1),b.b1)),b.W2);
      h=addT(h,addRowConst(m,b.b2));
    }
    h=layernorm(h,this.lnfg,this.lnfb);
    const logits=addRow(matmulNT(h,this.head),this.hb);
    return logits;
  }
  cloneParamsFrom(other){ for(let i=0;i<this.params.length;i++) this.params[i].data.set(other.params[i].data); }
  snapshot(){ return this.params.map(p=>Float64Array.from(p.data)); }
  loadSnapshot(s){ for(let i=0;i<this.params.length;i++) this.params[i].data.set(s[i]); }
}
function ones(n){ const t=new T(1,n); t.data.fill(1); t.isParam=true; return t; }
function zeros(n){ const t=new T(1,n); t.isParam=true; return t; }
function addRowConst(A,b){ return addRow(A,b); }

// ---------- Backward ----------
function backward(loss){
  loss.ensureGrad()[0]=1;
  for(let i=TAPE.length-1;i>=0;i--){ const node=TAPE[i]; if(node._bw && node.grad) node._bw(); }
}

// ---------- Adam ----------
class Adam {
  constructor(params,lr,b1,b2){ this.p=params;this.lr=lr;this.b1=b1||0.9;this.b2=b2||0.999;this.t=0;
    this.m=params.map(p=>new Float64Array(p.data.length));
    this.v=params.map(p=>new Float64Array(p.data.length)); }
  zero(){ for(const p of this.p){ if(p.grad) p.grad.fill(0); } }
  step(clip){ this.t++; const {b1,b2,lr}=this; const bc1=1-Math.pow(b1,this.t),bc2=1-Math.pow(b2,this.t);
    for(let k=0;k<this.p.length;k++){ const p=this.p[k]; if(!p.grad) continue;
      const m=this.m[k],v=this.v[k],g=p.grad;
      for(let i=0;i<g.length;i++){ let gi=g[i];
        if(clip){ if(gi>clip)gi=clip; else if(gi<-clip)gi=-clip; }
        m[i]=b1*m[i]+(1-b1)*gi; v[i]=b2*v[i]+(1-b2)*gi*gi;
        p.data[i]-= lr*(m[i]/bc1)/(Math.sqrt(v[i]/bc2)+1e-8);
      }}}
}

// ---------- Vocab & Countdown-lite task ----------
// tokens: PAD BOS N1..N9 EQ D0..D9 SEP S0 S1 S2 PLUS MINUS TIMES EOS
const VOCAB=[];
const TOK={};
function addTok(name){ TOK[name]=VOCAB.length; VOCAB.push(name); }
addTok('PAD'); addTok('BOS');
for(let i=1;i<=9;i++) addTok('N'+i);       // number-value tokens shown in prompt
addTok('EQ');
for(let i=0;i<=9;i++) addTok('D'+i);       // digits for the target
addTok('SEP');
addTok('S0'); addTok('S1'); addTok('S2'); addTok('S3');  // slot references (answer)
addTok('PLUS'); addTok('MINUS'); addTok('TIMES');
addTok('EOS');
const OPS={PLUS:(a,b)=>a+b, MINUS:(a,b)=>a-b, TIMES:(a,b)=>a*b};
const OPTOK=['PLUS','MINUS','TIMES'];
const SLOTTOK=['S0','S1','S2','S3'];

// task config: K = how many numbers must be combined (difficulty)
const CFG={ K:3 };
function setK(k){ CFG.K=k; }
function ansLen(){ return 2*CFG.K-1; }
// answer positions interleave slot/op: even->slot(0..K-1), odd->op
function allowedAt(posInAns){ // returns array of token ids allowed (constrained decoding)
  if(posInAns%2===0){ const a=[]; for(let i=0;i<CFG.K;i++) a.push(TOK[SLOTTOK[i]]); return a; }
  return [TOK.PLUS,TOK.MINUS,TOK.TIMES];
}
const ANSLEN=5; // legacy; use ansLen()

function evalArrangement(nums, slots, ops){
  // left-to-right evaluation over K numbers
  let v=nums[slots[0]];
  for(let i=1;i<slots.length;i++) v=OPS[ops[i-1]](v,nums[slots[i]]);
  return v;
}
// sample a solvable prompt: K numbers 1..9, target = value of a random valid arrangement, 0<=t<100
function samplePrompt(){
  const K=CFG.K;
  for(let tries=0;tries<400;tries++){
    const nums=[]; for(let i=0;i<K;i++) nums.push(1+randint(9));
    const perm=shuffle(range(K));
    const ops=[]; for(let i=0;i<K-1;i++) ops.push(OPTOK[randint(3)]);
    const t=evalArrangement(nums,perm,ops);
    if(t>=0 && t<100){ return {nums, target:t}; }
  }
  const nums=[]; for(let i=0;i<K;i++) nums.push(2); return {nums, target:2*K};
}
function shuffle(a){ a=a.slice(); for(let i=a.length-1;i>0;i--){ const j=randint(i+1); const t=a[i];a[i]=a[j];a[j]=t;} return a; }

function promptTokens(p){
  const ids=[TOK.BOS];
  for(let i=0;i<p.nums.length;i++) ids.push(TOK['N'+p.nums[i]]);
  ids.push(TOK.EQ, TOK['D'+Math.floor(p.target/10)], TOK['D'+(p.target%10)], TOK.SEP);
  return ids;
}
// parse answer token ids -> {slots, ops, valid, distinct}
function parseAnswer(ansIds){
  const L=ansLen();
  if(ansIds.length<L) return {valid:false};
  const slots=[], ops=[];
  for(let k=0;k<L;k++){ const t=ansIds[k]; const name=VOCAB[t];
    if(k%2===0){ const si=SLOTTOK.indexOf(name); if(si<0||si>=CFG.K) return {valid:false}; slots.push(si); }
    else { if(name==='PLUS'||name==='MINUS'||name==='TIMES') ops.push(name); else return {valid:false}; }
  }
  const distinct = new Set(slots).size===CFG.K;
  return {slots,ops,valid:true,distinct};
}
function reward(p, ansIds){
  const a=parseAnswer(ansIds);
  if(!a.valid) return {r:0, exact:false, value:null, valid:false};
  if(!a.distinct){ return {r:0.02, exact:false, value:null, valid:true, distinct:false}; }
  const v=evalArrangement(p.nums, a.slots, a.ops);
  const exact = (v===p.target);
  let r = exact ? 1.0 : 0.1 + 0.6*Math.exp(-Math.abs(v-p.target)/5);
  return {r, exact, value:v, valid:true, distinct:true};
}

// ---------- Sampling (autoregressive, constrained) ----------
function sampleCompletion(model, promptIds, temp, constrained, greedy){
  const ids=promptIds.slice();
  const ansIds=[]; const logps=[]; const chosen=[];
  const L=ansLen();
  for(let pos=0;pos<L;pos++){
    let logits;
    // forward without tape for speed
    const noTape=TAPE; TAPE=null;
    logits=model.forward(ids);
    TAPE=noTape;
    const V=model.cfg.vocab; const last=(ids.length-1)*V;
    // gather allowed
    let allowed = constrained? allowedAt(pos) : range(V);
    // softmax over allowed with temp
    let mx=-1e30; for(const t of allowed){ const z=logits.data[last+t]/temp; if(z>mx)mx=z; }
    let Z=0; const probs=[];
    for(const t of allowed){ const e=Math.exp(logits.data[last+t]/temp-mx); probs.push(e); Z+=e; }
    let pick=0;
    if(greedy){ let best=-1,bi=0; for(let i=0;i<allowed.length;i++) if(probs[i]>best){best=probs[i];bi=i;} pick=bi; }
    else { let rv=rand()*Z, acc=0; for(let i=0;i<allowed.length;i++){ acc+=probs[i]; if(rv<=acc){pick=i;break;} pick=i; } }
    const tok=allowed[pick];
    ids.push(tok); ansIds.push(tok); chosen.push(tok);
    logps.push(Math.log(probs[pick]/Z+1e-12));
  }
  return {ids, ansIds, chosen, sampleLogps:logps};
}
function range(n){ const a=new Array(n); for(let i=0;i<n;i++)a[i]=i; return a; }

// ---------- GRPO training step (PPO-clip surrogate, mu inner epochs, group baseline) ----------
function grpoStep(model, ref, opt, hp){
  const {batch, group, temp, beta, clip, entcoef, constrained, epsClip} = hp;
  const mu = hp.mu||1;
  const eps = (epsClip===undefined?0.2:epsClip);
  const V=model.cfg.vocab; const L=ansLen();
  // 1) sample rollouts (no grad) and record old logprobs (behavior policy)
  const rollouts=[];
  let sumR=0,cntR=0,sumExact=0,sumLen=0,sumValid=0;
  for(let b=0;b<batch;b++){
    const p=samplePrompt(); const pIds=promptTokens(p); const pl=pIds.length;
    const comps=[];
    for(let g=0;g<group;g++){
      const s=sampleCompletion(model, pIds, temp, constrained, false);
      const rw=reward(p, s.ansIds);
      comps.push({chosen:s.chosen, oldLogps:s.sampleLogps, fullIds:s.ids, promptLen:pl, rw});
      sumR+=rw.r; cntR++; if(rw.exact)sumExact++; if(rw.valid)sumValid++; sumLen+=L;
    }
    // group-relative advantage (critic-free baseline = the GRPO idea)
    const rs=comps.map(c=>c.rw.r);
    const mean=rs.reduce((a,x)=>a+x,0)/rs.length;
    let vv=0; for(const x of rs) vv+=(x-mean)*(x-mean); vv/=rs.length;
    const std=Math.sqrt(vv)+1e-4;
    for(const c of comps) c.adv=(c.rw.r-mean)/std;
    rollouts.push(...comps);
  }
  // 2) mu inner epochs of PPO-clip updates on the SAME rollouts
  let lastKL=0,lastEnt=0,lastPG=0;
  for(let epoch=0; epoch<mu; epoch++){
    opt.zero();
    let totalKL=0,totalEnt=0,totalPG=0,nTok=0;
    TAPE=[];
    for(const c of rollouts){
      const logits=model.forward(c.fullIds);               // with tape
      const save=TAPE; TAPE=null; const reflogits=ref.forward(c.fullIds); TAPE=save;
      const gl=logits.ensureGrad();
      const pl=c.promptLen;
      for(let pos=0;pos<L;pos++){
        const base=(pl-1+pos)*V;
        const allowed = constrained? allowedAt(pos): range(V);
        const tok=c.chosen[pos];
        let mx=-1e30; for(const t of allowed){ const z=logits.data[base+t]; if(z>mx)mx=z; }
        let Z=0; for(const t of allowed) Z+=Math.exp(logits.data[base+t]-mx);
        const logZ=Math.log(Z)+mx;
        const logp=logits.data[base+tok]-logZ;
        // reference logp (for KL penalty)
        let rmx=-1e30; for(const t of allowed){ const z=reflogits.data[base+t]; if(z>rmx)rmx=z; }
        let rZ=0; for(const t of allowed) rZ+=Math.exp(reflogits.data[base+t]-rmx);
        const reflogp=reflogits.data[base+tok]-(Math.log(rZ)+rmx);
        // entropy over allowed set
        let ent=0; const probs=[];
        for(const t of allowed){ const pv=Math.exp(logits.data[base+t]-logZ); probs.push(pv); ent-=pv*Math.log(pv+1e-12); }
        const adv=c.adv;
        const ratio=Math.exp(Math.max(-20,Math.min(20, logp - c.oldLogps[pos])));
        // PPO-clip: surrogate = min(ratio*adv, clip(ratio,1-eps,1+eps)*adv)
        // d surrogate / d logp : if clipped-branch active, gradient is 0; else ratio*adv
        const clipped = (adv>=0 && ratio>1+eps) || (adv<0 && ratio<1-eps);
        const dSurr_dlogp = clipped ? 0 : ratio*adv;   // maximize surrogate
        const rdiff=Math.max(-20,Math.min(20, reflogp-logp));
        const dKL_dlogp = beta*(1 - Math.exp(rdiff)); // minimize beta*KL_k3
        // loss = -surrogate + beta*KL - entcoef*ent  ; grad wrt logit_t via ([t==tok]-prob_t)
        const wChosen = -dSurr_dlogp + dKL_dlogp;
        for(let ai=0;ai<allowed.length;ai++){ const t=allowed[ai]; const pv=probs[ai];
          const ind=(t===tok)?1:0;
          gl[base+t]+= wChosen*(ind-pv);
          const logpv=Math.log(pv+1e-12);
          gl[base+t]+= entcoef*(pv*(logpv+ent)); // -entcoef*ent grad (pushes entropy up)
        }
        totalPG+= -ratio*adv; totalKL+= Math.exp(rdiff)-(reflogp-logp)-1; totalEnt+=ent; nTok++;
      }
    }
    for(const p of model.params){ if(p.grad){ for(let i=0;i<p.grad.length;i++) p.grad[i]/=nTok; } }
    for(let i=TAPE.length-1;i>=0;i--){ const node=TAPE[i]; if(node._bw&&node.grad) node._bw(); }
    TAPE=null;
    opt.step(clip);
    lastKL=totalKL/nTok; lastEnt=totalEnt/nTok; lastPG=totalPG/nTok;
  }
  return {
    reward: sumR/cntR, exact: sumExact/cntR, len: sumLen/cntR, valid:sumValid/cntR,
    kl:lastKL, ent:lastEnt, pg:lastPG
  };
}

// ---------- eval accuracy (greedy) ----------
function evalAccuracy(model, n, constrained){
  let ex=0;
  for(let i=0;i<n;i++){ const p=samplePrompt(); const pIds=promptTokens(p);
    const s=sampleCompletion(model,pIds,1.0,constrained,true); const rw=reward(p,s.ansIds); if(rw.exact)ex++; }
  return ex/n;
}

const API={ T, param, matmul, matmulNT, addRow, addT, gelu, layernorm, attention, embed, Model, Adam, backward,
  setSeed, rand, randn, randint,
  VOCAB, TOK, OPTOK, SLOTTOK, ANSLEN, CFG, setK, ansLen, samplePrompt, promptTokens, parseAnswer, reward, evalArrangement,
  sampleCompletion, grpoStep, evalAccuracy, allowedAt, get TAPE(){return TAPE;}, set TAPE(v){TAPE=v;} };
global.GRPO = API;
if(typeof module!=='undefined' && module.exports) module.exports=API;
})(typeof window!=='undefined'?window:global);
