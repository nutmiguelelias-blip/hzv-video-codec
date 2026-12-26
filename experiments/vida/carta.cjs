/* HZV small-canvas adapter, not the upstream full-page locator.
 * Original Carta modules remain verbatim under vendor/vida-chart.
 * Patch locations are known benchmark metadata, not found using the answer key.
 */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { createHash } = require('node:crypto');
const root = path.join(__dirname, 'vendor', 'vida-chart', 'app');
require(path.join(root, 'geometry.js'));
require(path.join(root, 'measure.js'));
require(path.join(root, 'target.js'));

function target(namespace, n = 40) {
  if (![40, 80, 160].includes(n)) throw new Error('Unsupported Carta grid');
  if (typeof namespace !== 'string' || !namespace) throw new Error('Missing namespace');
  const bits = [];
  // Same deterministic byte-to-bit construction as Carta tests/fixture.cjs,
  // with an explicit new namespace; this is not the official VIDA01 pattern.
  for (let j = 0; bits.length < n*n; j++) {
    const chunk = createHash('sha256').update(namespace + '/tile/' + n + '/' + j).digest();
    for (const byte of chunk) for (let bit = 7; bit >= 0; bit--) bits.push((byte >> bit) & 1);
  }
  const rows = Array.from({length:n}, (_,j) => bits.slice(j*n,(j+1)*n).join(''));
  return { id:'HZV-CARTA:' + namespace, marks:VidaTarget.marks, symbols:VidaTarget.symbols,
    blocks:[{left:0,top:0,n,pitch:20/n,bits:rows}] };
}

function readPatch(data, width, height, patch) {
  const {left, top, side, n} = patch;
  if (![40,80,160].includes(n) || ![left,top,side].every(Number.isFinite) || side <= 0)
    throw new Error('Invalid patch metadata');
  const density = side/n, count=n*n;
  const decisions=new Int8Array(count).fill(-1), values=new Uint8Array(count);
  const base={n,pitch:20/n,density,decisions,values,
    frame:{dx:0,dy:0,refined:false}, reason:null};
  if (left<0 || top<0 || left+side>width || top+side>height) return {...base,reason:'outside'};
  if (density < VidaRead.minSampling) return {...base,reason:'sampling'};
  const image={width,height,data};
  // Carta's bilinear sampler and its eight-weight centre pattern, with known
  // clean digital black/white levels 16/239. No fitting to the answer key.
  for(let j=0;j<count;j++) {
    const x=left+(j%n+.5)*density-.5, y=top+((j/n|0)+.5)*density-.5;
    let level=4*VidaGeometry.pixel(image,x,y);
    for(const v of [-.16,.16]) for(const u of [-.16,.16])
      level+=VidaGeometry.pixel(image,x+u*density,y+v*density);
    if (!Number.isFinite(level)) return {...base,reason:'outside',decisions:new Int8Array(count).fill(-1)};
    const normalized=VidaGeometry.clamp((level/8-16)/(239-16),0,1);
    values[j]=Math.round(normalized*255);
  }
  const sorted=Array.from(values).sort((a,b)=>a-b);
  if (sorted[Math.floor(.95*(count-1))]-sorted[Math.floor(.05*(count-1))] < 255*.15)
    return {...base,reason:'flat'};
  for(let j=0;j<count;j++) {
    if(values[j]<=VidaRead.cut*255) decisions[j]=1;
    else if(values[j]>=(1-VidaRead.cut)*255) decisions[j]=0;
  }
  return base;
}

function scoreFrame(frame, patches) {
  const data=Buffer.from(frame.gray_base64,'base64');
  if(!Number.isInteger(frame.width)||!Number.isInteger(frame.height)||data.length!==frame.width*frame.height)
    throw new Error('Invalid frame size');
  return patches.map(patch=>{
    const key=target(patch.namespace,patch.n);
    const measured={blocks:[readPatch(data,frame.width,frame.height,patch)]};
    // Actual, unmodified Carta scorer. The sampler never receives key bits.
    const result=VidaRead.score(measured,key).blocks[0];
    return {result,key};
  });
}

function summarize(block) {
  const {n,total,correct,wrong,unread,density,reason}=block;
  return {n,total,correct,wrong,unread,density,reason,
    coverage:(correct+wrong)/total,correct_pct:100*correct/total,
    wrong_pct:100*wrong/total,unread_pct:100*unread/total};
}

function compareFrames(request) {
  const {reference,candidate,metadata}=request;
  if(reference.length!==candidate.length||reference.length!==metadata.frames.length)
    throw new Error('Frame count mismatch');
  const frames=reference.map((ref,i)=>{
    const a=scoreFrame(ref,metadata.frames[i].patches);
    const b=scoreFrame(candidate[i],metadata.frames[i].patches);
    return {frame:i,patches:a.map((x,j)=>({target:x.key.id,
      reference:summarize(x.result),candidate:summarize(b[j].result),
      transitions:VidaRead.compare(x.result,b[j].result).counts}))};
  });
  const totals={total:0,correct:0,wrong:0,unread:0,reference_correct:0,reference_wrong:0,reference_unread:0};
  for(const f of frames) for(const p of f.patches) {
    for(const k of ['total','correct','wrong','unread']) totals[k]+=p.candidate[k];
    for(const k of ['correct','wrong','unread']) totals['reference_'+k]+=p.reference[k];
  }
  return {scope:'known-position Carta patches; full-page registration not tested',
    frames,totals,coverage:totals.total?(totals.correct+totals.wrong)/totals.total:null};
}

if(require.main===module) {
  try {
    const request=JSON.parse(fs.readFileSync(0,'utf8'));
    const result=request.action==='targets'?request.items.map(x=>target(x.namespace,x.n)):
      compareFrames(request);
    process.stdout.write(JSON.stringify(result)+'\n');
  } catch(error) { process.stderr.write(error.message+'\n');process.exitCode=1; }
}
module.exports={target,readPatch,scoreFrame,compareFrames};
