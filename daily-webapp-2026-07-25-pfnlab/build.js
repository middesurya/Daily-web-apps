const fs=require('fs');
let tpl=fs.readFileSync('index_template.html','utf8');
let eng=fs.readFileSync('engine.js','utf8').replace(/if \(typeof module[\s\S]*?\n}\n?$/,'');
const ck=fs.readFileSync('checkpoint.json','utf8');
tpl=tpl.replace('/*__ENGINE__*/',eng);
tpl=tpl.replace('/*__CHECKPOINT__*/','window.PFN_CHECKPOINT='+ck+';');
fs.writeFileSync('index.html',tpl);
console.log('index.html built:',(tpl.length/1024).toFixed(0),'KB');
// syntax validate the scripts by extracting between <script> tags
const scripts=[...tpl.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
scripts.forEach((s,i)=>{try{new Function(s);}catch(e){console.log('SCRIPT',i,'SYNTAX ERROR:',e.message);process.exit(1);}});
console.log('all',scripts.length,'inline scripts: syntax OK');
