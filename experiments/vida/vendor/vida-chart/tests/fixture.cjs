// Generador de pruebas independiente del lector y del rasterizador de PDF.
// Cubre solo la geometría útil. La cuadrícula se crea desde SHA-256.
const { createHash } = require('node:crypto');
function generator(seed) {
  let state = seed>>>0;
  return () => {
    state ^= state<<13; state ^= state>>>17; state ^= state<<5;
    return (state>>>0)/4294967296;
  };
}

function texture(index, n) {
  const bits=[];
  for(let j=0;bits.length<n*n;j++) {
    const chunk=createHash('sha256').update('VIDA01-T'+index+'-'+j).digest();
    for(const byte of chunk) for(let bit=7;bit>=0;bit--) bits.push((byte>>bit)&1);
  }
  return Uint8Array.from(bits.slice(0,n*n));
}
const sizes=[40,80,160];
const tiles=sizes.map((n,i)=>texture(i,n));
const symbols=['111101111','010111010','101010101','111010010'];
const mark=[[10,12],[170,12],[170,232],[10,232]];
function ink(x,y,o) {
  if(y<22 || y>222) {
    const k=(x<90 ? (y<122?0:3) : (y<122?1:2));
    if(o.noMark===k) return 0;
    const dx=x-mark[k][0],dy=y-mark[k][1], r=Math.max(Math.abs(dx),Math.abs(dy));
    if(r>=7) return 0;
    if(r>=5) return 1;
    if(r>=3) return 0;
    return +symbols[k][Math.floor((dy+3)/2)*3+Math.floor((dx+3)/2)];
  }
  if(o.marksOnly) return 0;
  if(y>=35 && y<=71 && x>12 && x<168) {
    const k=Math.round((x-20)/20);
    if(Math.abs(x-(20+k*20))>8 || (y>51 && y<55)) return 0;
    const step=[12,10,8,6,5,4,3,2][k]*25.4/600;
    return Math.abs(Math.floor((y<51 ? x : y)/step)%2);
  }
  if(y>89 && y<114) {
    if(x>13.5 && x<50.5) return +(x<32+.08749*(y-101.5));
    if(x>129.5 && x<166.5) return +(y<101.5-.08749*(x-148));
  }
  if(x>61 && x<119 && y>93 && y<151) {
    const dx=x-90,dy=y-122,r=dx*dx+dy*dy;
    if(r<6.25) return +(Math.max(Math.abs(dx),Math.abs(dy))<=1.8 && Math.min(Math.abs(dx),Math.abs(dy))<=.36);
    if(r<28.6*28.6) return +(Math.sin(72*Math.atan2(dy,dx))>0);
  }
  if(y>=165 && y<185 && x>=90 && x<168) {
    const k=Math.floor((x-90)/29),xx=x-90-k*29;
    if(xx>=20) return 0;
    const n=sizes[k],j=Math.floor((y-165)*n/20)*n+Math.floor(xx*n/20);
    if(o.flat) return o.flat;
    if(o.scramble) return tiles[k][(j*101+71)%(n*n)];
    return o.invert ? 1-tiles[k][j] : tiles[k][j];
  }
  if(y>203 && y<213) {
    const k=Math.round((x-17.5)/14.5);
    if(k>=0 && k<=10 && Math.abs(x-17.5-14.5*k)<6.25) return k/10;
  }
  return 0;
}

// Se calcula la proyección inversa en el modelo matemático del papel.
// El lector usa cuatro correspondencias y no recibe estos parámetros.
function shot(opts={}) {
  const o={width:1120,height:1400,scale:4.3,angle:0,skew:0,tiltX:0,tiltY:0,dx:0,dy:0,
    seed:47,noise:0,shadow:0,black:16,white:239,warp:0,aspect:1,background:103,...opts};
  const {width,height}=o, data=new Uint8Array(width*height);
  const cos=Math.cos(o.angle*Math.PI/180),sin=Math.sin(o.angle*Math.PI/180);
  const rng=generator(o.seed);
  for(let j=0;j<height;j++) for(let i=0;i<width;i++) {
    const u=(i+.5-width/2-o.dx)/o.scale,v=(j+.5-height/2-o.dy)/o.scale;
    const b=(-sin*u+cos*v)/o.aspect,a=(cos*u+sin*v-b*o.skew)*(o.mirror?-1:1);
    const t=(1-o.tiltX*a/100-o.tiltY*b/100)*(1+o.warp*(a*a+b*b)/20000);
    const x=90+a/t, y=122+b/t;
    const level=(x< -15||x>=195||y< -26.5||y>=270.5)?o.background:
      o.white-(o.white-o.black)*ink(x,y,o);
    const noise=o.noise*(rng()+rng()+rng()-1.5);
    data[j*width+i]=Math.round(Math.min(255,Math.max(0,(1-o.shadow*i/width)*level+noise)));
  }
  return {width,height,data};
}
module.exports={shot,tiles,mark,symbols,generator};
