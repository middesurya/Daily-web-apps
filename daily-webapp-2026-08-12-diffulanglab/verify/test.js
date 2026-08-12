"use strict";
const E = require("./engine.js");
const { T, Tape, matmul, addBias, add, scale, relu, transpose, softmaxRows,
  layernorm, embed, maskedCE, MDLM, ones, makeGrammar, sampleSeq, generate,
  trainStep, evalAcc, makeRNG } = E;

/* ---------------- finite-difference gradient checker ---------------------- */
function gradCheck(name, buildLoss, param, nCheck){
  // buildLoss(): returns {loss (1x1 T), tape}
  const { loss, tape } = buildLoss();
  tape.zeroGrad();
  tape.backward(loss);
  const analytic = Float64Array.from(param.grad);
  const eps = 1e-5;
  let maxRel = 0, worst = null;
  const idxs = [];
  const n = param.data.length;
  const step = Math.max(1, Math.floor(n / nCheck));
  for (let i = 0; i < n; i += step) idxs.push(i);
  for (const i of idxs){
    const orig = param.data[i];
    param.data[i] = orig + eps; const lp = buildLoss().loss.data[0];
    param.data[i] = orig - eps; const lm = buildLoss().loss.data[0];
    param.data[i] = orig;
    const num = (lp - lm) / (2*eps);
    const ana = analytic[i];
    const rel = Math.abs(num - ana) / (Math.max(1e-6, Math.abs(num)+Math.abs(ana)));
    if (rel > maxRel){ maxRel = rel; worst = {i, num, ana}; }
  }
  const ok = maxRel < 2e-4;
  console.log(`  [${ok?"PASS":"FAIL"}] ${name.padEnd(22)} maxRel=${maxRel.toExponential(2)}` +
    (worst? `  (num=${worst.num.toExponential(3)} ana=${worst.ana.toExponential(3)})`:""));
  return ok;
}

console.log("=== gradient checks (analytic vs central finite-diff) ===");
let allOk = true;
const rng = makeRNG(42);

// helper: sum of squares reducer as scalar T
function sumsq(tape, X){
  const o = new T(1,1); o._prev=[X]; tape.push(o);
  let s=0; for (let i=0;i<X.data.length;i++) s+=X.data[i]*X.data[i]; o.data[0]=s;
  o._backward=function(){ const g=o.grad[0]; for (let i=0;i<X.data.length;i++) X.grad[i]+=g*2*X.data[i]; };
  return o;
}

// 1) matmul
(()=>{
  const A = T.randn(4,3,1,rng), B = T.randn(3,5,1,rng);
  const build = ()=>{ const tp=new Tape(); tp.push(A);tp.push(B);
    const O = matmul(tp,A,B); return {loss:sumsq(tp,O),tape:tp}; };
  allOk &= gradCheck("matmul dA", build, A, 12);
  allOk &= gradCheck("matmul dB", build, B, 15);
})();

// 2) addBias
(()=>{
  const A = T.randn(4,3,1,rng), b = T.randn(1,3,1,rng);
  const build=()=>{ const tp=new Tape(); tp.push(A);tp.push(b); const O=addBias(tp,A,b); return {loss:sumsq(tp,O),tape:tp}; };
  allOk &= gradCheck("addBias dA", build, A, 12);
  allOk &= gradCheck("addBias db", build, b, 3);
})();

// 3) relu
(()=>{
  const A = T.randn(5,4,1,rng);
  const build=()=>{ const tp=new Tape(); tp.push(A); const O=relu(tp,A); return {loss:sumsq(tp,O),tape:tp}; };
  allOk &= gradCheck("relu dA", build, A, 20);
})();

// 4) softmaxRows  (W fixed OUTSIDE build so loss is deterministic across evals)
(()=>{
  const A = T.randn(4,5,1,rng);
  const W = T.randn(5,1,1,rng);
  const build=()=>{ const tp=new Tape(); tp.push(A); const O=softmaxRows(tp,A);
    const P=matmul(tp,O,W); return {loss:sumsq(tp,P),tape:tp}; };
  allOk &= gradCheck("softmaxRows dA", build, A, 20);
})();

// 5) layernorm
(()=>{
  const A = T.randn(4,6,1,rng), g = ones(1,6), b = T.randn(1,6,0.1,rng);
  const build=()=>{ const tp=new Tape(); tp.push(A);tp.push(g);tp.push(b); const O=layernorm(tp,A,g,b); return {loss:sumsq(tp,O),tape:tp}; };
  allOk &= gradCheck("layernorm dA", build, A, 24);
  allOk &= gradCheck("layernorm dg", build, g, 6);
  allOk &= gradCheck("layernorm db", build, b, 6);
})();

// 6) embed
(()=>{
  const Emb = T.randn(7,4,1,rng); const ids=[0,3,6,2,3];
  const build=()=>{ const tp=new Tape(); tp.push(Emb); const O=embed(tp,Emb,ids); return {loss:sumsq(tp,O),tape:tp}; };
  allOk &= gradCheck("embed dE", build, Emb, 28);
})();

// 7) maskedCE
(()=>{
  const logits = T.randn(5,4,1,rng); const targ=[1,2,0,3,1]; const w=Float64Array.from([1.5,0,2.0,0,1.0]);
  const build=()=>{ const tp=new Tape(); tp.push(logits); const O=maskedCE(tp,logits,targ,w); return {loss:O,tape:tp}; };
  allOk &= gradCheck("maskedCE dlogits", build, logits, 20);
})();

// 8) full MDLM forward+loss wrt several params
(()=>{
  const cfg={V:5,d:16,L:8,dff:32,nLayer:2};
  const m = new MDLM(cfg, makeRNG(7));
  const ids=[0,1,2,3,4,0,1,2]; const targ=ids.slice(); const w=Float64Array.from([1,0,1,0,1,0,1,0]);
  const build=()=>{ const tp=new Tape(); for (const p of m.params) tp.push(p);
    const lg=m.forward(tp,ids); const O=maskedCE(tp,lg,targ,w); return {loss:O,tape:tp}; };
  for (const nm of ["E","Wq","Wout","W1","ln1g","Pos","bout"]){
    const p = m.params.find(pp=>pp.name===nm);
    allOk &= gradCheck("MDLM d"+nm, build, p, 16);
  }
})();

console.log(allOk ? "\nALL GRADIENT CHECKS PASSED ✅" : "\nSOME GRADIENT CHECKS FAILED ❌");

/* ------------------- convergence / behavior verification ------------------ */
console.log("\n=== training convergence on ring-Markov grammar ===");
const cfg = {V:5, d:32, L:16, dff:64, nLayer:2};
const trng = makeRNG(123);
const model = new MDLM(cfg, makeRNG(2026));
model._rng = trng;
const Tr = makeGrammar(cfg.V, 0.06, 0.88); // ring: i -> i+1 (matches the app)
// dataset
const N = 400;
const data = []; for (let i=0;i<N;i++) data.push(sampleSeq(Tr, cfg.L, makeRNG(1000+i)));
const test = []; for (let i=0;i<80;i++) test.push(sampleSeq(Tr, cfg.L, makeRNG(9000+i)));
const tsampler = ()=> 0.05 + 0.9*trng(); // t in [0.05,0.95]

const acc0 = evalAcc(model, cfg, test, 0.5, makeRNG(5));
console.log(`  masked-acc @ p=0.5 before training: ${(acc0*100).toFixed(1)}%`);
const t0 = Date.now();
const bs = 16; let step=0; let lastLoss=0;
for (let epoch=0; epoch<35; epoch++){
  // shuffle indices
  const idx = [...Array(N).keys()];
  for (let i=idx.length-1;i>0;i--){ const j=Math.floor(trng()*(i+1)); [idx[i],idx[j]]=[idx[j],idx[i]]; }
  for (let b=0;b+bs<=N;b+=bs){
    const batch = idx.slice(b,b+bs).map(k=>data[k]);
    lastLoss = trainStep(model, cfg, batch, tsampler, "invT");
    model.adamStep(3e-3);
    step++;
  }
  if (epoch%5===4){
    const acc = evalAcc(model, cfg, test, 0.5, makeRNG(5));
    console.log(`  epoch ${String(epoch+1).padStart(2)}  loss=${lastLoss.toFixed(3)}  masked-acc@0.5=${(acc*100).toFixed(1)}%`);
  }
}
const acc1 = evalAcc(model, cfg, test, 0.5, makeRNG(5));
const dt = ((Date.now()-t0)/1000).toFixed(1);
console.log(`  final masked-acc @ p=0.5: ${(acc1*100).toFixed(1)}%   (${step} steps, ${dt}s)`);

/* bigram-statistics fidelity: generated sequences should match Tr transitions */
function bigramStats(seqs, K){
  const C = Array.from({length:K},()=>new Array(K).fill(0));
  for (const s of seqs) for (let i=1;i<s.length;i++) C[s[i-1]][s[i]]++;
  for (let a=0;a<K;a++){ let tot=C[a].reduce((x,y)=>x+y,0)||1; for (let b=0;b<K;b++) C[a][b]/=tot; }
  return C;
}
const gen = [];
for (let i=0;i<60;i++){ const g = generate(model, cfg, {steps:8, rng:makeRNG(700+i), strategy:"confidence", sample:true, temperature:0.7}); gen.push(g.ids); }
const Bg = bigramStats(gen, cfg.V);
const Bt = bigramStats(data, cfg.V);
let klSum=0, cnt=0;
for (let a=0;a<cfg.V;a++) for (let b=0;b<cfg.V;b++){ const p=Bt[a][b], q=Bg[a][b]; if (p>1e-6){ klSum += p*Math.log(p/(q+1e-6)); cnt++; } }
console.log(`  generated-vs-true bigram KL ≈ ${(klSum/cfg.V).toFixed(4)} (lower=better)`);
console.log(`  true    argmax-next per symbol: ${Bt.map((r,a)=>a+"→"+r.indexOf(Math.max(...r))).join(" ")}`);
console.log(`  learned argmax-next per symbol: ${Bg.map((r,a)=>a+"→"+r.indexOf(Math.max(...r))).join(" ")}`);

/* infilling demo: fix endpoints far apart on the ring, mask middle */
const clampA = {0:0, 15:4};
const inf = generate(model, cfg, {steps:8, rng:makeRNG(55), strategy:"confidence", clamp:clampA});
console.log(`  infill fix x0=0,x15=4 -> ${inf.ids.join("")}`);
console.log("\nDONE.");
