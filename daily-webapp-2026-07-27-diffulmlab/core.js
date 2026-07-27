/* ============================================================================
   DiffuLM Lab — core engine
   A hand-written reverse-mode tensor autodiff + a *bidirectional* (non-causal)
   transformer trained as a MASKED DISCRETE DIFFUSION denoiser (LLaDA-style).
   Zero dependencies. Runs identically in Node (for offline verification) and
   in the browser (embedded into index.html).
   ========================================================================== */
(function (root) {
'use strict';

/* ----------------------------- RNG (seeded) ------------------------------ */
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
let RAND = mulberry32(1234567);
function setSeed(s){RAND = mulberry32(s>>>0);}
function rnd(){return RAND();}
function randn(){ // Box-Muller
  let u=0,v=0; while(u===0)u=rnd(); while(v===0)v=rnd();
  return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);
}
function randint(n){return Math.floor(rnd()*n);}
function choice(arr){return arr[randint(arr.length)];}

/* ------------------------------- Tensor ---------------------------------- */
// A 2-D tensor [rows, cols] backed by Float64Array, with reverse-mode autodiff.
class T {
  constructor(rows, cols, data){
    this.r = rows; this.c = cols; this.n = rows*cols;
    this.data = data || new Float64Array(this.n);
    this.grad = new Float64Array(this.n);
    this._back = null;      // closure that propagates grad to parents
    this._prev = null;      // parent tensors (for topo sort)
  }
  static from(rows, cols, arr){ const t=new T(rows,cols); t.data.set(arr); return t; }
}
function zeros(r,c){return new T(r,c);}
function randT(r,c,scale){ const t=new T(r,c); const s=scale===undefined?0.02:scale; for(let i=0;i<t.n;i++)t.data[i]=randn()*s; return t; }

/* ------------------------------- Ops ------------------------------------- */
// matmul: a[n,k] @ b[k,m] -> [n,m]
function matmul(a,b){
  const n=a.r,k=a.c,m=b.c;
  const out=new T(n,m);
  const A=a.data,B=b.data,O=out.data;
  for(let i=0;i<n;i++){ const ai=i*k; const oi=i*m;
    for(let p=0;p<k;p++){ const av=A[ai+p]; if(av===0)continue; const bp=p*m;
      for(let j=0;j<m;j++) O[oi+j]+=av*B[bp+j];
    }
  }
  out._prev=[a,b];
  out._back=function(){
    const GO=out.grad, GA=a.grad, GB=b.grad;
    // dA = GO @ b^T ; dB = a^T @ GO
    for(let i=0;i<n;i++){ const oi=i*m, ai=i*k;
      for(let p=0;p<k;p++){ let s=0; const bp=p*m;
        for(let j=0;j<m;j++) s+=GO[oi+j]*B[bp+j];
        GA[ai+p]+=s;
      }
    }
    for(let p=0;p<k;p++){ const bp=p*m;
      for(let i=0;i<n;i++){ const av=A[i*k+p]; if(av===0)continue; const oi=i*m;
        for(let j=0;j<m;j++) GB[bp+j]+=av*GO[oi+j];
      }
    }
  };
  return out;
}
// add row-vector bias b[1,m] to a[n,m]
function addRow(a,b){
  const n=a.r,m=a.c; const out=new T(n,m);
  for(let i=0;i<n;i++)for(let j=0;j<m;j++)out.data[i*m+j]=a.data[i*m+j]+b.data[j];
  out._prev=[a,b];
  out._back=function(){
    for(let i=0;i<n;i++)for(let j=0;j<m;j++){ const g=out.grad[i*m+j]; a.grad[i*m+j]+=g; b.grad[j]+=g; }
  };
  return out;
}
// elementwise add (same shape)
function add(a,b){
  const out=new T(a.r,a.c);
  for(let i=0;i<a.n;i++)out.data[i]=a.data[i]+b.data[i];
  out._prev=[a,b];
  out._back=function(){ for(let i=0;i<a.n;i++){ a.grad[i]+=out.grad[i]; b.grad[i]+=out.grad[i]; } };
  return out;
}
function scale(a,s){
  const out=new T(a.r,a.c);
  for(let i=0;i<a.n;i++)out.data[i]=a.data[i]*s;
  out._prev=[a]; out._back=function(){ for(let i=0;i<a.n;i++)a.grad[i]+=out.grad[i]*s; };
  return out;
}
function gelu(a){
  const out=new T(a.r,a.c);
  const c=Math.sqrt(2/Math.PI);
  for(let i=0;i<a.n;i++){ const x=a.data[i]; const t=Math.tanh(c*(x+0.044715*x*x*x)); out.data[i]=0.5*x*(1+t); }
  out._prev=[a];
  out._back=function(){
    for(let i=0;i<a.n;i++){ const x=a.data[i];
      const t=Math.tanh(c*(x+0.044715*x*x*x));
      const sech2=1-t*t;
      const dt=c*(1+3*0.044715*x*x)*sech2;
      const d=0.5*(1+t)+0.5*x*dt;
      a.grad[i]+=out.grad[i]*d;
    }
  };
  return out;
}
// layernorm over each row, with gamma[1,m], beta[1,m]
function layernorm(a,g,b){
  const n=a.r,m=a.c; const out=new T(n,m);
  const mean=new Float64Array(n), inv=new Float64Array(n);
  const eps=1e-5;
  for(let i=0;i<n;i++){ let mu=0; const off=i*m;
    for(let j=0;j<m;j++)mu+=a.data[off+j]; mu/=m; mean[i]=mu;
    let v=0; for(let j=0;j<m;j++){ const d=a.data[off+j]-mu; v+=d*d; } v/=m;
    const iv=1/Math.sqrt(v+eps); inv[i]=iv;
    for(let j=0;j<m;j++)out.data[off+j]=((a.data[off+j]-mu)*iv)*g.data[j]+b.data[j];
  }
  out._prev=[a,g,b];
  out._back=function(){
    for(let i=0;i<n;i++){ const off=i*m, iv=inv[i], mu=mean[i];
      // normalized value xh
      let sumDy=0,sumDyXh=0;
      for(let j=0;j<m;j++){ const xh=(a.data[off+j]-mu)*iv; const dy=out.grad[off+j]*g.data[j];
        sumDy+=dy; sumDyXh+=dy*xh; g.grad[j]+=out.grad[off+j]*xh; b.grad[j]+=out.grad[off+j]; }
      for(let j=0;j<m;j++){ const xh=(a.data[off+j]-mu)*iv; const dy=out.grad[off+j]*g.data[j];
        a.grad[off+j]+=(iv/m)*(m*dy - sumDy - xh*sumDyXh);
      }
    }
  };
  return out;
}
function transpose(a){
  const n=a.r,m=a.c; const out=new T(m,n);
  for(let i=0;i<n;i++)for(let j=0;j<m;j++)out.data[j*n+i]=a.data[i*m+j];
  out._prev=[a]; out._back=function(){ for(let i=0;i<n;i++)for(let j=0;j<m;j++)a.grad[i*m+j]+=out.grad[j*n+i]; };
  return out;
}
// softmax over each row (bidirectional — NO causal mask)
function softmaxRows(a){
  const n=a.r,m=a.c; const out=new T(n,m);
  for(let i=0;i<n;i++){ const off=i*m; let mx=-Infinity;
    for(let j=0;j<m;j++)if(a.data[off+j]>mx)mx=a.data[off+j];
    let s=0; for(let j=0;j<m;j++){ const e=Math.exp(a.data[off+j]-mx); out.data[off+j]=e; s+=e; }
    for(let j=0;j<m;j++)out.data[off+j]/=s;
  }
  out._prev=[a];
  out._back=function(){
    for(let i=0;i<n;i++){ const off=i*m; let dot=0;
      for(let j=0;j<m;j++)dot+=out.grad[off+j]*out.data[off+j];
      for(let j=0;j<m;j++)a.grad[off+j]+=out.data[off+j]*(out.grad[off+j]-dot);
    }
  };
  return out;
}
// concat two tensors along columns: a[n,p], b[n,q] -> [n,p+q]
function concatCols(list){
  const n=list[0].r; let m=0; for(const t of list)m+=t.c;
  const out=new T(n,m);
  let coff=0;
  for(const t of list){ for(let i=0;i<n;i++)for(let j=0;j<t.c;j++)out.data[i*m+coff+j]=t.data[i*t.c+j]; coff+=t.c; }
  out._prev=list.slice();
  out._back=function(){ let co=0; for(const t of list){ for(let i=0;i<n;i++)for(let j=0;j<t.c;j++)t.grad[i*t.c+j]+=out.grad[i*m+co+j]; co+=t.c; } };
  return out;
}
// gather rows from table[V,D] by ids -> [len,D]
function gather(table,ids){
  const D=table.c, L=ids.length; const out=new T(L,D);
  for(let i=0;i<L;i++){ const off=ids[i]*D; for(let j=0;j<D;j++)out.data[i*D+j]=table.data[off+j]; }
  out._prev=[table];
  out._back=function(){ for(let i=0;i<L;i++){ const off=ids[i]*D; for(let j=0;j<D;j++)table.grad[off+j]+=out.grad[i*D+j]; } };
  return out;
}
// masked cross-entropy: logits[L,V], targets[L], positions=list of indices to score.
// returns {loss: scalar T, probs: Float64Array[L*V]} ; only listed positions contribute.
function crossEntropyMasked(logits,targets,positions){
  const L=logits.r,V=logits.c; const out=new T(1,1);
  const probs=new Float64Array(L*V);
  let loss=0; const K=positions.length||1;
  for(let pi=0;pi<positions.length;pi++){ const i=positions[pi]; const off=i*V; let mx=-Infinity;
    for(let j=0;j<V;j++)if(logits.data[off+j]>mx)mx=logits.data[off+j];
    let s=0; for(let j=0;j<V;j++){ const e=Math.exp(logits.data[off+j]-mx); probs[off+j]=e; s+=e; }
    for(let j=0;j<V;j++)probs[off+j]/=s;
    loss += -Math.log(Math.max(probs[off+targets[i]],1e-12));
  }
  out.data[0]=loss/K;
  out._prev=[logits];
  out._back=function(){
    const scaleg=out.grad[0]/K;
    for(let pi=0;pi<positions.length;pi++){ const i=positions[pi]; const off=i*V; const tgt=targets[i];
      for(let j=0;j<V;j++){ let g=probs[off+j]; if(j===tgt)g-=1; logits.grad[off+i*0+j]+=g*scaleg; }
    }
  };
  return {loss:out,probs:probs};
}

/* --------------------------- backward driver ----------------------------- */
function backward(root){
  const topo=[]; const seen=new Set();
  (function build(t){ if(!t||seen.has(t))return; seen.add(t); if(t._prev)for(const p of t._prev)build(p); topo.push(t); })(root);
  root.grad[0]=1;
  for(let i=topo.length-1;i>=0;i--){ const t=topo[i]; if(t._back)t._back(); }
}

/* ------------------------------ Adam -------------------------------------- */
class Adam {
  constructor(params,lr,b1,b2,wd){
    this.p=params; this.lr=lr||3e-3; this.b1=b1||0.9; this.b2=b2||0.999; this.wd=wd||0; this.t=0;
    this.m=params.map(p=>new Float64Array(p.n));
    this.v=params.map(p=>new Float64Array(p.n));
  }
  zero(){ for(const p of this.p)p.grad.fill(0); }
  step(){
    this.t++; const b1=this.b1,b2=this.b2,lr=this.lr;
    const c1=1-Math.pow(b1,this.t), c2=1-Math.pow(b2,this.t);
    for(let k=0;k<this.p.length;k++){ const p=this.p[k],m=this.m[k],v=this.v[k];
      for(let i=0;i<p.n;i++){ let g=p.grad[i]; if(this.wd)g+=this.wd*p.data[i];
        m[i]=b1*m[i]+(1-b1)*g; v[i]=b2*v[i]+(1-b2)*g*g;
        const mh=m[i]/c1, vh=v[i]/c2;
        p.data[i]-=lr*mh/(Math.sqrt(vh)+1e-8);
      }
    }
  }
}

/* ===================== The bidirectional transformer ===================== */
// Config: D model dim, H heads, Layers, V vocab, L max seq len.
class DiffuTransformer {
  constructor(cfg){
    this.cfg=cfg; const {D,H,Layers,V,L}=cfg; this.dh=D/H;
    const s=1/Math.sqrt(D);
    this.tok=randT(V,D,0.03);            // token embedding
    this.pos=randT(L,D,0.02);            // positional embedding
    this.blocks=[];
    for(let l=0;l<Layers;l++){
      const b={
        ln1g:this.ones(D), ln1b:zeros(1,D),
        wq:[],wk:[],wv:[],
        wo:randT(D,D,s),
        ln2g:this.ones(D), ln2b:zeros(1,D),
        w1:randT(D,4*D,s), b1:zeros(1,4*D),
        w2:randT(4*D,D,s), b2:zeros(1,D),
      };
      for(let h=0;h<H;h++){ b.wq.push(randT(D,this.dh,s)); b.wk.push(randT(D,this.dh,s)); b.wv.push(randT(D,this.dh,s)); }
      this.blocks.push(b);
    }
    this.lnfg=this.ones(D); this.lnfb=zeros(1,D);
    // weight-tied unembedding uses tok^T; keep separate bias
    this.ub=zeros(1,V);
    this.params=this.collect();
  }
  ones(D){ const t=zeros(1,D); t.data.fill(1); return t; }
  collect(){
    const p=[this.tok,this.pos,this.lnfg,this.lnfb,this.ub];
    for(const b of this.blocks){ p.push(b.ln1g,b.ln1b,b.wo,b.ln2g,b.ln2b,b.w1,b.b1,b.w2,b.b2);
      for(const w of b.wq)p.push(w); for(const w of b.wk)p.push(w); for(const w of b.wv)p.push(w); }
    return p;
  }
  // forward: ids[L] -> logits [L,V]
  forward(ids){
    const {D,H,L}=this.cfg; const n=ids.length; const dh=this.dh;
    let x=gather(this.tok,ids);                 // [n,D]
    // add positional (slice first n rows)
    const posSlice=new T(n,D); for(let i=0;i<n;i++)for(let j=0;j<D;j++)posSlice.data[i*D+j]=this.pos.data[i*D+j];
    // treat posSlice as constant (no grad needed to reduce cost? keep grad to train pos)
    posSlice._prev=[this.pos];
    posSlice._back=function(){ for(let i=0;i<n;i++)for(let j=0;j<D;j++)this.pos.grad[i*D+j]+=posSlice.grad[i*D+j]; }.bind(this);
    x=add(x,posSlice);
    const invsq=1/Math.sqrt(dh);
    for(const b of this.blocks){
      const h1=layernorm(x,b.ln1g,b.ln1b);
      const heads=[];
      for(let h=0;h<H;h++){
        const q=matmul(h1,b.wq[h]);           // [n,dh]
        const k=matmul(h1,b.wk[h]);
        const v=matmul(h1,b.wv[h]);
        let sc=matmul(q,transpose(k));         // [n,n]
        sc=scale(sc,invsq);
        const at=softmaxRows(sc);              // bidirectional
        heads.push(matmul(at,v));              // [n,dh]
      }
      const cat=concatCols(heads);             // [n,D]
      const attnOut=matmul(cat,b.wo);
      x=add(x,attnOut);                        // residual
      const h2=layernorm(x,b.ln2g,b.ln2b);
      let f=matmul(h2,b.w1); f=addRow(f,b.b1); f=gelu(f);
      f=matmul(f,b.w2); f=addRow(f,b.b2);
      x=add(x,f);                              // residual
    }
    x=layernorm(x,this.lnfg,this.lnfb);
    // unembed: logits = x @ tok^T + ub
    let logits=matmul(x,transpose(this.tok));  // [n,V]
    logits=addRow(logits,this.ub);
    return logits;
  }
  numParams(){ let s=0; for(const p of this.params)s+=p.n; return s; }
}

/* ===================== Vocab & synthetic grammar ======================== */
// AgreeLang: fixed length 8. Positions:
// 0 BOS | 1 DET | 2 ADJ | 3 NOUN | 4 VERB | 5 DET2 | 6 NOUN2 | 7 EOS
// number agreement chains: DET->NOUN->VERB and DET2->NOUN2.
const SPECIAL=['[PAD]','[BOS]','[EOS]','[MASK]'];
const DET_S=['a','the'];            // 'a'=singular, 'the'=either
const DET_P=['two','many','the'];   // plural-capable
const ADJ=['red','blue','big','small'];
const NOUN_S=['cat','dog','bird','fox'];
const NOUN_P=['cats','dogs','birds','foxes'];
const VERB_S=['sees','likes','hears','chases'];
const VERB_P=['see','like','hear','chase'];

function buildVocab(){
  const toks=[...SPECIAL];
  const uniq=new Set(toks);
  for(const w of [...DET_S,...DET_P,...ADJ,...NOUN_S,...NOUN_P,...VERB_S,...VERB_P]) if(!uniq.has(w)){uniq.add(w);toks.push(w);}
  const stoi={},itos={};
  toks.forEach((t,i)=>{stoi[t]=i;itos[i]=t;});
  return {toks,stoi,itos,V:toks.length,
    PAD:stoi['[PAD]'],BOS:stoi['[BOS]'],EOS:stoi['[EOS]'],MASK:stoi['[MASK]']};
}
const VOCAB=buildVocab();
const SEQLEN=8;

// sample one grammatical sentence as token ids
function sampleSentence(){
  const number=rnd()<0.5?'s':'p';
  const det= number==='s'?choice(DET_S):choice(DET_P);
  const adj=choice(ADJ);
  const noun= number==='s'?choice(NOUN_S):choice(NOUN_P);
  const verb= number==='s'?choice(VERB_S):choice(VERB_P);
  const number2=rnd()<0.5?'s':'p';
  const det2= number2==='s'?choice(DET_S):choice(DET_P);
  const noun2= number2==='s'?choice(NOUN_S):choice(NOUN_P);
  const words=['[BOS]',det,adj,noun,verb,det2,noun2,'[EOS]'];
  return words.map(w=>VOCAB.stoi[w]);
}
// validate grammaticality of a decoded id sequence (positions 1..6 meaningful)
function isGrammatical(ids){
  const w=ids.map(i=>VOCAB.itos[i]);
  const numOf=(x,setS,setP)=>setS.includes(x)?'s':(setP.includes(x)?'p':null);
  if(w[0]!=='[BOS]'||w[7]!=='[EOS]')return false;
  if(!ADJ.includes(w[2]))return false;
  const nN=numOf(w[3],NOUN_S,NOUN_P); if(!nN)return false;
  const nV=numOf(w[4],VERB_S,VERB_P); if(!nV)return false;
  if(nN!==nV)return false;
  // det must be compatible with noun number
  if(nN==='s'&&!(DET_S.includes(w[1])||w[1]==='the'))return false;
  if(nN==='p'&&!(DET_P.includes(w[1])))return false;
  const nN2=numOf(w[6],NOUN_S,NOUN_P); if(!nN2)return false;
  if(nN2==='s'&&!(DET_S.includes(w[5])||w[5]==='the'))return false;
  if(nN2==='p'&&!(DET_P.includes(w[5])))return false;
  return true;
}

/* ===================== Masked-diffusion training ======================== */
// forward process q(x_t|x_0): each token independently replaced by [MASK] with prob t.
function corrupt(ids,tRate){
  const out=ids.slice(); const mask=[];
  for(let i=0;i<out.length;i++){ if(rnd()<tRate){ out[i]=VOCAB.MASK; mask.push(i); } }
  if(mask.length===0){ const i=1+randint(out.length-2); out[i]=VOCAB.MASK; mask.push(i); }
  return {x:out,masked:mask};
}
// one training step over a minibatch; returns avg loss and masked-token accuracy
function trainStep(model,opt,batchSize){
  opt.zero(); let lossSum=0, correct=0, total=0;
  for(let b=0;b<batchSize;b++){
    const clean=sampleSentence();
    const tRate=0.15+rnd()*0.8;                 // sample noise level ~U(0.15,0.95)
    const {x,masked}=corrupt(clean,tRate);
    const logits=model.forward(x);
    const {loss,probs}=crossEntropyMasked(logits,clean,masked);
    backward(loss);
    lossSum+=loss.data[0];
    const V=VOCAB.V;
    for(const i of masked){ let arg=0,mx=-Infinity; const off=i*V;
      for(let j=0;j<V;j++)if(logits.data[off+j]>mx){mx=logits.data[off+j];arg=j;}
      if(arg===clean[i])correct++; total++;
    }
  }
  // average grads over batch
  for(const p of model.params)for(let i=0;i<p.n;i++)p.grad[i]/=batchSize;
  opt.step();
  return {loss:lossSum/batchSize, acc:total?correct/total:0};
}

/* ===================== Reverse diffusion / generation =================== */
// argmax + confidence for each position from logits
function decodeLogits(logits){
  const L=logits.r,V=logits.c; const arg=new Int32Array(L), conf=new Float64Array(L);
  for(let i=0;i<L;i++){ const off=i*V; let mx=-Infinity;
    for(let j=0;j<V;j++)if(logits.data[off+j]>mx)mx=logits.data[off+j];
    let s=0; for(let j=0;j<V;j++)s+=Math.exp(logits.data[off+j]-mx);
    let best=0,bp=-Infinity; for(let j=0;j<V;j++){ const p=Math.exp(logits.data[off+j]-mx)/s; if(p>bp){bp=p;best=j;} }
    arg[i]=best; conf[i]=bp;
  }
  return {arg,conf};
}
// sample a token from a row with temperature
function sampleRow(logits,i,temp){
  const V=logits.c; const off=i*V; let mx=-Infinity;
  for(let j=0;j<V;j++)if(logits.data[off+j]>mx)mx=logits.data[off+j];
  const p=new Float64Array(V); let s=0;
  const tp=Math.max(temp,1e-3);
  for(let j=0;j<V;j++){ const e=Math.exp((logits.data[off+j]-mx)/tp); p[j]=e; s+=e; }
  let r=rnd()*s, acc=0;
  for(let j=0;j<V;j++){ acc+=p[j]; if(r<=acc)return {tok:j,prob:p[j]/s}; }
  return {tok:V-1,prob:p[V-1]/s};
}
// Iterative parallel denoising (LLaDA-style confidence remasking).
// opts: steps, temp, strategy ('confidence'|'random'), fixed (map pos->tok), init (ids or null)
// onStep(stepIndex, currentIds, info) callback for animation.
function generate(model,opts){
  opts=opts||{}; const steps=opts.steps||8; const temp=opts.temp===undefined?0.7:opts.temp;
  const strategy=opts.strategy||'confidence';
  const L=SEQLEN; let cur=new Int32Array(L);
  const fixed=opts.fixed||{};
  const fixedSet=new Set(Object.keys(fixed).map(Number));
  for(let i=0;i<L;i++)cur[i]= (i in fixed)?fixed[i]:VOCAB.MASK;
  // Always anchor BOS/EOS unless caller overrode
  if(!(0 in fixed))cur[0]=VOCAB.BOS;
  if(!(7 in fixed))cur[7]=VOCAB.EOS;
  const anchored=new Set([0,7,...fixedSet]);
  const trace=[];
  for(let s=0;s<steps;s++){
    const logits=model.forward(Array.from(cur));
    const {arg,conf}=decodeLogits(logits);
    // positions still masked & not anchored
    const maskedPos=[]; for(let i=0;i<L;i++)if(cur[i]===VOCAB.MASK&&!anchored.has(i))maskedPos.push(i);
    if(maskedPos.length===0){ trace.push({ids:Array.from(cur),reveal:[],conf:Array.from(conf)}); break; }
    // how many to reveal this step (linear schedule)
    const remaining=steps-s;
    const revealCount=Math.max(1,Math.ceil(maskedPos.length/remaining));
    // score positions
    let order=maskedPos.slice();
    if(strategy==='confidence') order.sort((a,b)=>conf[b]-conf[a]);
    else if(strategy==='l2r') order.sort((a,b)=>a-b);
    else { for(let i=order.length-1;i>0;i--){ const j=randint(i+1); const t=order[i];order[i]=order[j];order[j]=t; } }
    const reveal=order.slice(0,revealCount);
    for(const i of reveal){
      let tok;
      if(temp<=1e-3){ tok=arg[i]; }
      else { tok=sampleRow(logits,i,temp).tok; }
      cur[i]=tok;
    }
    trace.push({ids:Array.from(cur),reveal:reveal.slice(),conf:Array.from(conf)});
  }
  return {ids:Array.from(cur),trace,text:Array.from(cur).map(i=>VOCAB.itos[i]).join(' ')};
}

/* --------------------------- exports ------------------------------------- */
const API={T,zeros,randT,matmul,addRow,add,scale,gelu,layernorm,transpose,softmaxRows,
  concatCols,gather,crossEntropyMasked,backward,Adam,DiffuTransformer,
  VOCAB,SEQLEN,sampleSentence,isGrammatical,corrupt,trainStep,generate,decodeLogits,
  setSeed,rnd,randn,mulberry32};
if(typeof module!=='undefined'&&module.exports)module.exports=API;
root.DiffuLM=API;
})(typeof window!=='undefined'?window:globalThis);
