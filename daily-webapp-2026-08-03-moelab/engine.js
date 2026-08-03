// MoE engine — standalone for node validation. Same code embeds in index.html.
'use strict';

// ---------- deterministic RNG ----------
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}

// ---------- linalg helpers (plain arrays) ----------
function zeros(n){return new Float64Array(n);}
function randn(rng){let u=0,v=0;while(u===0)u=rng();while(v===0)v=rng();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);}

function softmax(z){
  let m=-Infinity;for(let i=0;i<z.length;i++)if(z[i]>m)m=z[i];
  let s=0;const o=new Float64Array(z.length);
  for(let i=0;i<z.length;i++){o[i]=Math.exp(z[i]-m);s+=o[i];}
  for(let i=0;i<z.length;i++)o[i]/=s;return o;
}

// ---------- dataset: multi-modal 2D classification ----------
// Several Gaussian clusters; classes assigned so distinct input regions exist
// -> experts can specialize by region. Returns {X:[[x,y]], Y:[label], nc, modes}
function makeDataset(kind, n, rng){
  const X=[],Y=[];let nc, modes=[];
  if(kind==='clusters'){
    // 8 blobs on a ring, 4 classes (each class = 2 opposite-ish blobs) -> nonlinear
    const M=8; nc=4;
    for(let m=0;m<M;m++){const a=2*Math.PI*m/M;modes.push([Math.cos(a)*2.2,Math.sin(a)*2.2,m%nc]);}
    for(let i=0;i<n;i++){const m=(rng()*M)|0;const c=modes[m];X.push([c[0]+randn(rng)*0.28,c[1]+randn(rng)*0.28]);Y.push(c[2]);}
  } else if(kind==='spirals'){
    nc=3;
    for(let i=0;i<n;i++){const c=(rng()*nc)|0;const t=rng();const r=t*2.6+0.25;const a=t*3.2+c*2*Math.PI/nc+randn(rng)*0.14;X.push([r*Math.cos(a),r*Math.sin(a)]);Y.push(c);}
  } else { // grid: 3x3 checker of 2 classes -> forces many local boundaries
    nc=2;
    for(let i=0;i<n;i++){const x=(rng()*2-1)*2.6,y=(rng()*2-1)*2.6;const gx=Math.floor((x+2.7)/1.8),gy=Math.floor((y+2.7)/1.8);X.push([x,y]);Y.push((gx+gy)&1);}
  }
  return {X,Y,nc,modes};
}

// ---------- MoE model ----------
// One MoE layer: router -> topK experts (2-layer MLP each) -> weighted combine.
// Optional shared always-on expert (DeepSeekMoE), aux load-balance loss (Switch),
// loss-free bias balancing (DeepSeek V3), expert capacity / token dropping (GShard).
class MoE{
  constructor(cfg){
    this.cfg=Object.assign({inDim:2,nc:3,E:6,H:12,topK:2,shared:false,
      auxAlpha:0.02,useAux:true,useLossFree:false,lossFreeU:0.02,
      capacityFactor:0,lr:0.02,seed:1},cfg);
    const c=this.cfg;const rng=mulberry32(c.seed);
    const Et=c.E+(c.shared?1:0); this.Et=Et; // total experts incl shared
    // router (only over routed experts, not shared)
    this.Wr=Array.from({length:c.E},()=>Float64Array.from({length:c.inDim},()=>randn(rng)*0.5));
    this.br=zeros(c.E);
    this.bias=zeros(c.E); // loss-free routing bias
    // experts
    const mk=(o,i)=>Array.from({length:o},()=>Float64Array.from({length:i},()=>randn(rng)*Math.sqrt(2/i)));
    this.W1=[],this.b1=[],this.W2=[],this.b2=[];
    for(let e=0;e<Et;e++){this.W1.push(mk(c.H,c.inDim));this.b1.push(zeros(c.H));this.W2.push(mk(c.nc,c.H));this.b2.push(zeros(c.nc));}
    this._initAdam();
    this.step=0;
    this.loadEMA=Float64Array.from({length:c.E},()=>1/c.E);
  }
  _initAdam(){
    this.m={};this.v={};
    const reg=(name,arr)=>{this.m[name]=arr.map(r=>r?zeros(r.length):null);this.v[name]=arr.map(r=>r?zeros(r.length):null);};
    reg('Wr',this.Wr);this.m.br=zeros(this.cfg.E);this.v.br=zeros(this.cfg.E);
    reg('W1',this.W1.flat());reg('b1',this.b1);reg('W2',this.W2.flat());reg('b2',this.b2);
    this.mFlat={W1:this.m['W1'],W2:this.m['W2']};this.vFlat={W1:this.v['W1'],W2:this.v['W2']};
  }
  expertForward(e,x){ // returns {h, pre, out}
    const c=this.cfg;const W1=this.W1[e],b1=this.b1[e],W2=this.W2[e],b2=this.b2[e];
    const pre=new Float64Array(c.H),h=new Float64Array(c.H);
    for(let j=0;j<c.H;j++){let s=b1[j];const w=W1[j];for(let i=0;i<c.inDim;i++)s+=w[i]*x[i];pre[j]=s;h[j]=s>0?s:0;}
    const out=new Float64Array(c.nc);
    for(let k=0;k<c.nc;k++){let s=b2[k];const w=W2[k];for(let j=0;j<c.H;j++)s+=w[j]*h[j];out[k]=s;}
    return {h,pre,out};
  }
  // forward for a single sample; returns everything needed for backward + telemetry
  forward(x){
    const c=this.cfg;
    // router logits
    const z=new Float64Array(c.E);
    for(let e=0;e<c.E;e++){let s=this.br[e];const w=this.Wr[e];for(let i=0;i<c.inDim;i++)s+=w[i]*x[i];z[e]=s;}
    const s=softmax(z);
    // selection scores include loss-free bias
    const sel=Array.from({length:c.E},(_,e)=>[e,z[e]+this.bias[e]]);
    sel.sort((a,b)=>b[1]-a[1]);
    const chosen=sel.slice(0,c.topK).map(p=>p[0]);
    // combination weights = renormalized softmax over chosen (Mixtral style)
    let Z=0;for(const e of chosen)Z+=s[e];
    const w={};for(const e of chosen)w[e]=s[e]/Z;
    // compute expert outputs (chosen + shared)
    const ex={};for(const e of chosen)ex[e]=this.expertForward(e,x);
    const y=new Float64Array(c.nc);
    for(const e of chosen){const o=ex[e].out;const we=w[e];for(let k=0;k<c.nc;k++)y[k]+=we*o[k];}
    let sh=null;
    if(c.shared){const se=c.E;sh=this.expertForward(se,x);for(let k=0;k<c.nc;k++)y[k]+=sh.out[k];}
    return {z,s,chosen,w,Z,ex,sh,y};
  }
  // train one minibatch, returns metrics
  trainBatch(X,Y,idx){
    const c=this.cfg;const N=idx.length;
    // grad accumulators
    const gWr=this.Wr.map(r=>zeros(r.length)),gbr=zeros(c.E);
    const Et=this.Et;
    const gW1=this.W1.map(m=>m.map(r=>zeros(r.length))),gb1=this.b1.map(r=>zeros(r.length));
    const gW2=this.W2.map(m=>m.map(r=>zeros(r.length))),gb2=this.b2.map(r=>zeros(r.length));
    let loss=0,correct=0;
    const routeCount=zeros(c.E); // top-1 count for f_e
    const probSum=zeros(c.E);    // sum s_e for P_e
    let dropped=0;
    // capacity setup
    let cap=Infinity, capUsed=zeros(c.E);
    if(c.capacityFactor>0)cap=Math.max(1,Math.floor(c.capacityFactor*N*c.topK/c.E));
    // first pass telemetry for P_e uses all; do single pass
    const dsAux=zeros(c.E); // dL/ds from aux (added per sample below)
    // We need f_e known for aux grad; approximate with running counts from selection.
    // Do routing selection first for all, gather counts, then second pass for grads.
    const fwd=new Array(N);
    for(let n=0;n<N;n++){const f=this.forward(X[idx[n]]);fwd[n]=f;
      for(let e=0;e<c.E;e++)probSum[e]+=f.s[e];
      routeCount[f.chosen[0]]++;
    }
    const f_e=routeCount.map(x=>x/N), P_e=probSum.map(x=>x/N);
    for(let n=0;n<N;n++){
      const x=X[idx[n]],label=Y[idx[n]],f=fwd[n];
      // capacity drop: if top expert over capacity, drop token (only residual/shared used)
      let chosen=f.chosen, w=f.w;
      if(c.capacityFactor>0){
        const keep=[];for(const e of chosen){if(capUsed[e]<cap){keep.push(e);capUsed[e]++;}}
        if(keep.length===0){dropped++;}
        // renormalize weights over kept
        if(keep.length<chosen.length){let Z=0;for(const e of keep)Z+=f.s[e];w={};for(const e of keep)w[e]=Z>0?f.s[e]/Z:0;chosen=keep;}
      }
      // recombine y with (possibly) dropped experts
      const y=new Float64Array(c.nc);
      for(const e of chosen){const o=f.ex[e].out;const we=w[e];for(let k=0;k<c.nc;k++)y[k]+=we*o[k];}
      if(c.shared)for(let k=0;k<c.nc;k++)y[k]+=f.sh.out[k];
      const p=softmax(y);
      let li=-Math.log(Math.max(p[label],1e-12));loss+=li;
      let pred=0;for(let k=1;k<c.nc;k++)if(p[k]>p[pred])pred=k;if(pred===label)correct++;
      const dy=new Float64Array(c.nc);for(let k=0;k<c.nc;k++)dy[k]=(p[k]-(k===label?1:0))/N;
      // backprop into experts + gather dL/dw_e
      const dw={};
      const backExpert=(e,scale)=>{ // scale = w_e (routed) or 1 (shared)
        const eo=f.ex[e]||f.sh;const {h,pre}=eo;
        // dOut = scale*dy
        const dh=new Float64Array(c.H);
        for(let k=0;k<c.nc;k++){const g=scale*dy[k];gb2[e][k]+=g;const w2=this.W2[e][k],gw2=gW2[e][k];for(let j=0;j<c.H;j++){gw2[j]+=g*h[j];dh[j]+=g*w2[j];}}
        for(let j=0;j<c.H;j++){if(pre[j]<=0)continue;const g=dh[j];gb1[e][j]+=g;const gw1=gW1[e][j];for(let i=0;i<c.inDim;i++)gw1[i]+=g*x[i];}
      };
      for(const e of chosen){backExpert(e,w[e]);let d=0;for(let k=0;k<c.nc;k++)d+=dy[k]*f.ex[e].out[k];dw[e]=d;}
      if(c.shared)backExpert(c.E,1);
      // dL/ds_j from combination (only chosen), renorm softmax over chosen
      const ds=zeros(c.E);
      let Zc=0;for(const e of chosen)Zc+=f.s[e];
      let A=0;for(const e of chosen)A+=dw[e]*f.s[e];
      for(const e of chosen)ds[e]+=dw[e]/Zc-A/(Zc*Zc);
      // aux loss grad on s_e (all e): dL/ds_e += alpha*E*f_e/N  (P_e=mean s_e)
      if(c.useAux){for(let e=0;e<c.E;e++)ds[e]+=c.auxAlpha*c.E*f_e[e]/N;}
      // softmax backward z<-s
      let dot=0;for(let e=0;e<c.E;e++)dot+=f.s[e]*ds[e];
      for(let e=0;e<c.E;e++){const dz=f.s[e]*(ds[e]-dot);gbr[e]+=dz;const gw=gWr[e];for(let i=0;i<c.inDim;i++)gw[i]+=dz*x[i];}
    }
    // aux loss value (telemetry)
    let auxL=0;for(let e=0;e<c.E;e++)auxL+=f_e[e]*P_e[e];auxL*=c.E;
    // Adam update
    this.step++;const b1a=0.9,b2a=0.999,eps=1e-8,lr=c.lr;
    const bc1=1-Math.pow(b1a,this.step),bc2=1-Math.pow(b2a,this.step);
    const upd=(P,G,M,V)=>{for(let i=0;i<P.length;i++){const g=G[i];M[i]=b1a*M[i]+(1-b1a)*g;V[i]=b2a*V[i]+(1-b2a)*g*g;P[i]-=lr*(M[i]/bc1)/(Math.sqrt(V[i]/bc2)+eps);}};
    for(let e=0;e<c.E;e++){upd(this.Wr[e],gWr[e],this.m.Wr[e],this.v.Wr[e]);}
    upd(this.br,gbr,this.m.br,this.v.br);
    for(let e=0;e<Et;e++){
      for(let j=0;j<c.H;j++){const fi=e*c.H+j;upd(this.W1[e][j],gW1[e][j],this.mFlat.W1[fi],this.vFlat.W1[fi]);}
      upd(this.b1[e],gb1[e],this.m.b1[e],this.v.b1[e]);
      for(let k=0;k<c.nc;k++){const fi=e*c.nc+k;upd(this.W2[e][k],gW2[e][k],this.mFlat.W2[fi],this.vFlat.W2[fi]);}
      upd(this.b2[e],gb2[e],this.m.b2[e],this.v.b2[e]);
    }
    // loss-free bias update (no gradient)
    if(c.useLossFree){const avg=N*c.topK/c.E;for(let e=0;e<c.E;e++){const err=avg-routeCount2(fwd,e,c.topK);this.bias[e]+=c.lossFreeU*Math.sign(err);}}
    // update EMA load (top-1 fraction)
    for(let e=0;e<c.E;e++)this.loadEMA[e]=0.9*this.loadEMA[e]+0.1*f_e[e];
    return {loss:loss/N,acc:correct/N,auxL,f_e,P_e,dropped:dropped/N,util:Array.from(routeCount).map(x=>x/N)};
  }
  // full top-k route counts for loss-free (fraction over all selected slots)
}
function routeCount2(fwd,e,topK){let c=0;for(const f of fwd)if(f.chosen.includes(e))c++;return c;}

// ---------- self-test ----------
if(typeof module!=='undefined'&&require.main===module){
  console.log('=== MoE engine validation ===');
  const rng=mulberry32(42);
  for(const kind of ['clusters','spirals','grid']){
    const ds=makeDataset(kind,900,rng);
    const model=new MoE({inDim:2,nc:ds.nc,E:6,H:14,topK:2,useAux:true,auxAlpha:0.02,lr:0.03,seed:7});
    const N=ds.X.length;const idxAll=Array.from({length:N},(_,i)=>i);
    let last;
    for(let ep=0;ep<60;ep++){
      // shuffle
      for(let i=N-1;i>0;i--){const j=(rng()*(i+1))|0;[idxAll[i],idxAll[j]]=[idxAll[j],idxAll[i]];}
      for(let b=0;b<N;b+=48){last=model.trainBatch(ds.X,ds.Y,idxAll.slice(b,b+48));}
    }
    const ent=(u)=>{let s=u.reduce((a,b)=>a+b,0)||1;let h=0;for(const x of u){const p=x/s;if(p>0)h-=p*Math.log(p);}return h/Math.log(u.length);};
    console.log(`${kind.padEnd(9)} acc=${(last.acc*100).toFixed(1)}%  loss=${last.loss.toFixed(3)}  auxL=${last.auxL.toFixed(3)}  loadEntropy=${ent(last.util).toFixed(3)} util=[${last.util.map(x=>x.toFixed(2)).join(',')}]`);
  }
  // collapse test: no aux loss should reduce entropy vs aux
  console.log('\n=== load-balancing: aux ON vs OFF (clusters) ===');
  for(const useAux of [true,false]){
    const rng2=mulberry32(3);const ds=makeDataset('clusters',900,rng2);
    const model=new MoE({inDim:2,nc:ds.nc,E:8,H:12,topK:1,useAux,auxAlpha:0.04,lr:0.03,seed:5});
    const N=ds.X.length;const idx=Array.from({length:N},(_,i)=>i);let last;
    for(let ep=0;ep<50;ep++){for(let i=N-1;i>0;i--){const j=(rng2()*(i+1))|0;[idx[i],idx[j]]=[idx[j],idx[i]];}for(let b=0;b<N;b+=48)last=model.trainBatch(ds.X,ds.Y,idx.slice(b,b+48));}
    const ent=(u)=>{let s=u.reduce((a,b)=>a+b,0)||1;let h=0;for(const x of u){const p=x/s;if(p>0)h-=p*Math.log(p);}return h/Math.log(u.length);};
    console.log(`aux=${useAux?'ON ':'OFF'}  acc=${(last.acc*100).toFixed(1)}%  loadEntropy=${ent(last.util).toFixed(3)}  util=[${last.util.map(x=>x.toFixed(2)).join(',')}]`);
  }
  // loss-free test
  console.log('\n=== loss-free bias balancing (clusters, aux OFF) ===');
  {
    const rng2=mulberry32(9);const ds=makeDataset('clusters',900,rng2);
    const model=new MoE({inDim:2,nc:ds.nc,E:8,H:12,topK:1,useAux:false,useLossFree:true,lossFreeU:0.03,lr:0.03,seed:11});
    const N=ds.X.length;const idx=Array.from({length:N},(_,i)=>i);let last;
    for(let ep=0;ep<50;ep++){for(let i=N-1;i>0;i--){const j=(rng2()*(i+1))|0;[idx[i],idx[j]]=[idx[j],idx[i]];}for(let b=0;b<N;b+=48)last=model.trainBatch(ds.X,ds.Y,idx.slice(b,b+48));}
    const ent=(u)=>{let s=u.reduce((a,b)=>a+b,0)||1;let h=0;for(const x of u){const p=x/s;if(p>0)h-=p*Math.log(p);}return h/Math.log(u.length);};
    console.log(`loss-free  acc=${(last.acc*100).toFixed(1)}%  loadEntropy=${ent(last.util).toFixed(3)}  util=[${last.util.map(x=>x.toFixed(2)).join(',')}]  bias=[${Array.from(model.bias).map(x=>x.toFixed(2)).join(',')}]`);
  }
}
if(typeof module!=='undefined')module.exports={MoE,makeDataset,mulberry32,softmax};
