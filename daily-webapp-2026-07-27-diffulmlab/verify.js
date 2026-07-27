const D=require('./core.js');
D.setSeed(42);
console.log('Vocab size V =',D.VOCAB.V,'| seqlen',D.SEQLEN);
const cfg={D:48,H:3,Layers:2,V:D.VOCAB.V,L:D.SEQLEN};
const model=new D.DiffuTransformer(cfg);
console.log('params =',model.numParams());

// sanity: a couple sentences
for(let i=0;i<3;i++){const s=D.sampleSentence();console.log('sample:',s.map(x=>D.VOCAB.itos[x]).join(' '),'grammatical?',D.isGrammatical(s));}

const opt=new D.Adam(model.params,4e-3,0.9,0.999,1e-4);
const t0=Date.now();
let last;
for(let step=1;step<=600;step++){
  last=D.trainStep(model,opt,16);
  if(step%50===0)console.log('step',step,'loss',last.loss.toFixed(3),'maskAcc',(last.acc*100).toFixed(1)+'%');
}
console.log('train time',((Date.now()-t0)/1000).toFixed(1),'s');

// unconditional generation grammaticality
let g=0,N=200;
for(let i=0;i<N;i++){const r=D.generate(model,{steps:8,temp:0.7,strategy:'confidence'});if(D.isGrammatical(r.ids))g++;}
console.log('UNCONDITIONAL grammatical:',(g/N*100).toFixed(1)+'% of',N);

// show a few generations + their denoising traces length
for(let i=0;i<5;i++){const r=D.generate(model,{steps:8,temp:0.6});console.log('gen:',r.text,'| grammatical',D.isGrammatical(r.ids));}

// 1-step vs many-step quality
for(const steps of [1,2,4,8,16]){let gg=0;for(let i=0;i<150;i++){const r=D.generate(model,{steps,temp:0.6});if(D.isGrammatical(r.ids))gg++;}console.log('steps='+steps,'grammatical',(gg/150*100).toFixed(1)+'%');}

// INFILLING: pin NOUN (pos3) to a plural noun, check verb becomes plural
console.log('--- infilling test: pin pos3=cats (plural) ---');
let agree=0,M=100;
for(let i=0;i<M;i++){
  const r=D.generate(model,{steps:8,temp:0.5,fixed:{3:D.VOCAB.stoi['cats']}});
  const verb=D.VOCAB.itos[r.ids[4]];
  const plural=['see','like','hear','chase'].includes(verb);
  if(plural)agree++;
}
console.log('verb agreed plural after pinning plural noun:',(agree/M*100).toFixed(1)+'%');
// pin singular verb, check noun becomes singular (right->left dependency)
console.log('--- infilling test: pin pos4=sees (singular verb), check noun singular ---');
let ag2=0;
for(let i=0;i<M;i++){
  const r=D.generate(model,{steps:8,temp:0.5,fixed:{4:D.VOCAB.stoi['sees']}});
  const noun=D.VOCAB.itos[r.ids[3]];
  if(['cat','dog','bird','fox'].includes(noun))ag2++;
}
console.log('noun singular after pinning singular verb (RIGHT-context):',(ag2/M*100).toFixed(1)+'%');
