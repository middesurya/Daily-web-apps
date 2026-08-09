const R = require('./engine.js');
function baseCfg(over){return Object.assign({G:8,temp:1.0,klCoef:0.02,entCoef:0.005,clipLow:0.2,clipHigh:0.2,innerEpochs:2,verifier:R.honestVerifier,scaleByStd:true},over||{});}
function sample(a,n){const o=[];for(let i=0;i<n;i++)o.push(a[(Math.random()*a.length)|0]);return o;}

// round-number hack verifier: rewards ANY answer ending in 0 (a lazy grader that "likes round numbers")
function roundHack(s,pr){return s.t1===0?1:0;}

console.log('=== MUL difficulty: how far does SFT get? ===');
R.setSeed(1);
let mul=R.makeProblems('mul');
let P=R.makePolicy(),opt=new R.Adam(P.params(),0.02);
for(let k of [40,80,160,400]){const target=k;for(let i=0;i<(k===40?40:k-(k===40?0:0));i++);}
// just do incremental
P=R.makePolicy();opt=new R.Adam(P.params(),0.02);
let hist=[];
for(let i=0;i<600;i++){R.sftStep(P,opt,mul,32);if((i+1)%100===0)hist.push([i+1,R.evalAccuracy(P,mul)]);}
console.log('  SFT acc by step:',hist.map(h=>`${h[0]}:${(h[1]*100).toFixed(0)}%`).join('  '));

console.log('\n=== Test 3b: entropy collapse on MUL with weak base ===');
function run3(entCoef,clipHigh,label){
  R.setSeed(11);
  let Pp=R.makePolicy(),op=new R.Adam(Pp.params(),0.02);
  for(let i=0;i<90;i++)R.sftStep(Pp,op,mul,32); // weak base
  let rf=R.clonePolicy(Pp),ro=new R.Adam(Pp.params(),0.01);
  const c=baseCfg({entCoef,clipHigh,klCoef:0.0,temp:1.1});
  let ents=[],rews=[];
  for(let s=0;s<250;s++){const info=R.grpoStep(Pp,rf,ro,sample(mul,16),c);ents.push(info.entropy);rews.push(info.meanReward);}
  const acc=R.evalAccuracy(Pp,mul);
  console.log(`  ${label}: ent ${ents[0].toFixed(3)}->${ents[ents.length-1].toFixed(3)}  reward ${rews[0].toFixed(3)}->${rews[rews.length-1].toFixed(3)}  greedyAcc ${(acc*100).toFixed(0)}%`);
  return {entEnd:ents[ents.length-1],rewEnd:rews[rews.length-1],acc};
}
let v=run3(0.0,0.2,'vanilla            ');
let h=run3(0.03,0.4,'clip-higher+entropy');
console.log(`  entropy sustained: ${h.entEnd>v.entEnd?'YES':'no'} ; reward higher: ${h.rewEnd>v.rewEnd?'YES':'no'} ; acc higher: ${h.acc>v.acc?'YES':'no'}`);

console.log('\n=== Test 4b: reward hacking with round-number grader (add) ===');
R.setSeed(23);
let add=R.makeProblems('add');
let Ph=R.makePolicy(),oh=new R.Adam(Ph.params(),0.02);
for(let i=0;i<120;i++)R.sftStep(Ph,oh,add,32);
console.log(`  base true acc ${(R.evalAccuracy(Ph,add)*100).toFixed(0)}%`);
let rfh=R.clonePolicy(Ph),roh=new R.Adam(Ph.params(),0.01);
let ch=baseCfg({verifier:roundHack,klCoef:0.005});
let pr=[],tr=[];
for(let s=0;s<250;s++){const info=R.grpoStep(Ph,rfh,roh,sample(add,16),ch);pr.push(info.meanReward);tr.push(info.meanTrue);}
console.log(`  proxy reward (ends-in-0): ${pr[0].toFixed(3)} -> ${pr[pr.length-1].toFixed(3)}`);
console.log(`  TRUE accuracy:            ${tr[0].toFixed(3)} -> ${tr[tr.length-1].toFixed(3)}`);
console.log(`  HACKED: ${pr[pr.length-1]>0.8 && tr[tr.length-1]<tr[0]?'YES (proxy up, true DOWN)':'partial'}`);
