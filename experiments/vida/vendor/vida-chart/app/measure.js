// Lector independiente de las respuestas. No accede a los bits de la carta.
(function (root) {
  'use strict';
  const { clamp, mean, median, quantile, reader, scaleAt, locate } = root.VidaGeometry;
  const minSampling = 1.2;
  const cut = .36;

  // Transición papel-tinta en los cuatro lados de un cuadro de 20 mm.
  // La interpolación nunca prueba si un desplazamiento da más aciertos.
  function border(read, x, y, nx, ny, black, white) {
    const profile = [];
    const contrast = white-black;
    for (let k = -28; k <= 28; k++) {
      const t = k / 20;
      const line = [];
      for (let n = 0; n < 61; n++) {
        const along = (n-30)*.304;
        line.push(read(x+t*nx-along*ny, y+t*ny+along*nx));
      }
      // La tinta ocupa parte de la línea. Usamos el percentil oscuro.
      profile.push((white-quantile(line,.12))/contrast);
    }
    const inside = median(profile.slice(-8)), outside = median(profile.slice(0,8));
    if (!(inside - outside > .17) || outside > .29) return null;
    const threshold = (inside + outside)/2;
    for (let j = 1; j < profile.length-2; j++) {
      const a = profile[j-1], b = profile[j];
      if (a < threshold && b >= threshold && profile[j+1] >= threshold && profile[j+2] >= threshold) {
        return (j-29+(threshold-a)/(b-a))/20;
      }
    }
    return null;
  }

  function localFrame(read, loc, block) {
    const x = block.left+10, y = block.top+10;
    const bg = [];
    for (let i=-8; i<=8; i++) {
      bg.push(read(x+i,y-12), read(x+i,y+11.4), read(x+12,y+i), read(x-12,y+i));
    }
    const white = median(bg);
    const inkRatio = median(loc.blacks.map((b,i) => b/Math.max(loc.whites[i],1)));
    const black = inkRatio*white;
    const a = border(read,x-10,y,1,0,black,white);
    const b = border(read,x+10,y,-1,0,black,white);
    const c = border(read,x,y-10,0,1,black,white);
    const d = border(read,x,y+10,0,-1,black,white);
    // Mantener el tamaño nominal. Un ensanchamiento simétrico de la tinta
    // no debe cambiar el paso de las muestras al otro extremo de la matriz.
    const okX = a != null && b != null && Math.abs(a+b) < .70;
    const okY = c != null && d != null && Math.abs(c+d) < .70;
    const dx = okX ? (a-b)/2 : 0, dy = okY ? (c-d)/2 : 0;
    return { black,white,dx,dy,edges:[a,b,c,d],refined:okX && okY };
  }

  function readBlock(im, loc, block) {
    const { left,top,n,pitch } = block;
    const count = n*n;
    const read = reader(im,loc.h);
    const frame = localFrame(read,loc,block);
    const { black,white,dx,dy } = frame;
    const density = Math.min(...[[0,0],[20,0],[0,20],[20,20]].flatMap(
      ([x,y]) => scaleAt(loc.h,left+x,top+y)
    ))*pitch;
    const values = new Uint8Array(count), decisions = new Int8Array(count).fill(-1);
    const base = { n,pitch,density,frame,values,decisions };
    if (white-black < 36 || !Number.isFinite(white-black)) return { ...base, reason:'contrast' };
    if (density < minSampling) return { ...base, reason:'sampling' };

    const positions = [-.16,.16];
    const hist = new Uint32Array(256);
    for (let j = 0; j < count; j++) {
      const x = left+dx+(j%n+.5)*pitch, y = top+dy+((j/n|0)+.5)*pitch;
      let level = 4*read(x,y);
      for (const v of positions) for (const u of positions) {
        level += read(x+u*pitch, y+v*pitch);
      }
      if (!Number.isFinite(level)) return { ...base, reason:'outside' };
      const v = Math.round(255*clamp((level/8-black)/(white-black),0,1));
      values[j] = v;
      hist[v]++;
    }
    // Un recuadro vacío o casi uniforme no cuenta como una serie de blancos.
    function rank(p) {
      let sum = 0;
      for (let i=0; i<hist.length; i++) {
        sum += hist[i];
        if (sum >= count*p) return i;
      }
      return 255;
    }
    if (rank(.95)-rank(.05) < 255*.15) return { ...base, reason:'flat' };
    for (let j = 0; j < count; j++) {
      if (values[j] <= cut*255) decisions[j] = 1;
      else if (values[j] >= (1-cut)*255) decisions[j] = 0;
    }
    return { ...base, reason:null };
  }

  // Prueba auxiliar de contraste con los 72 pares. Intensidades de cámara,
  // sin corrección radiométrica. No se convierte a MTF ni a resolución óptica.
  function star(loc, read) {
    const result = [];
    for (const radius of [25,16,10,6,4]) {
      const sample = deg => {
        const a = Math.PI/180*deg;
        return read(90+radius*Math.cos(a),122+radius*Math.sin(a));
      };
      const diffs = Array.from({length:72},(_,i) =>
        sample(5*i+3.75) - sample(5*i+1.25));
      const difference = median(diffs);
      result.push({ radius, difference, positive:diffs.filter(x=>x>0).length });
    }
    return result;
  }
  function measure(im, layout) {
    const { marks,symbols,blocks } = layout;
    const loc = locate(im,{ marks,symbols });
    if (loc.error) return loc;
    return {
      width:im.width, height:im.height, marks:loc.marks, ramp:loc.ramp,
      star:star(loc,reader(im,loc.h)),
      blocks:blocks.map(({left,top,n,pitch})=>readBlock(im,loc,{left,top,n,pitch}))
    };
  }
  // Esta lista independiente permite pasar al lector solo la geometría.
  function layout(target) {
    return { marks:target.marks,symbols:target.symbols,
      blocks:target.blocks.map(({left,top,n,pitch})=>({left,top,n,pitch})) };
  }

  // Esta es la primera función que tiene acceso a las respuestas correctas.
  function score(measurement, target) {
    if (measurement.error) return measurement;
    const blocks = measurement.blocks.map((block,index) => {
      const { decisions,n } = block;
      const truth = target.blocks[index].bits;
      const flags = new Int8Array(n*n);
      let correct=0, wrong=0, unread=0, whiteCorrect=0, blackCorrect=0;
      for (let j=0;j<n*n;j++) {
        if (decisions[j] === -1) { unread++; continue; }
        if (decisions[j] === Number(truth[j/n|0][j%n])) {
          flags[j]=1;
          correct++;
          if (decisions[j] === 1) blackCorrect++; else whiteCorrect++;
        } else {
          flags[j]=-1;
          wrong++;
        }
      }
      return { ...block, flags, total:n*n, correct, wrong, unread, whiteCorrect, blackCorrect };
    });
    return { ...measurement, blocks, chart:target.id };
  }
  function analyze(im, target) {
    return score(measure(im, layout(target)), target);
  }
  // El reporte omite nombre de archivo, imagen, perfil de color y metadatos EXIF.
  function summary(result, source, originalSize) {
    if (!result || result.error) throw new Error('No data');
    const round = x => Math.round(x*10000)/10000;
    return {
      version:'1.0.0', chart:result.chart, source,
      originalSize:originalSize || [result.width,result.height],
      analyzedSize:[result.width,result.height],
      limits:{ darkMax:cut,lightMin:1-cut,minPixelsPerCell:minSampling },
      star:result.star.map(r=>({radiusMm:r.radius,whiteMinusBlack:round(r.difference),positivePairs:r.positive})),
      blocks:result.blocks.map(b=>({
        size:b.n, cellMm:b.pitch, pixelsPerCell:round(b.density), adjustmentMm:[round(b.frame.dx),round(b.frame.dy)],
        edgesRefined:b.frame.refined, total:b.total,correct:b.correct,wrong:b.wrong,unread:b.unread,
        correctPct:round(b.correct*100/b.total),wrongPct:round(b.wrong*100/b.total),
        unreadPct:round(b.unread*100/b.total),reason:b.reason
      }))
    };
  }

  // Tabla de transición. Una coincidencia repetida también puede ser un error:
  // al comparar dos lecturas contra la clave podemos localizar ese caso.
  function compare(a,b) {
    if (a.n!==b.n || a.total!==b.total) throw new RangeError('Different grid sizes');
    const states=['wrong','unread','correct'];
    const table=Object.fromEntries(states.map(s=>[s,{wrong:0,unread:0,correct:0}]));
    let better=0,worse=0;
    const changes=new Int8Array(a.total), repeated=new Int8Array(a.total);
    for(let j=0;j<a.total;j++) {
      const x=a.flags[j],y=b.flags[j];
      table[states[x+1]][states[y+1]]++;
      changes[j]=Math.sign(y-x);
      if(x===y) repeated[j]=x;
      better+=+(y>x); worse+=+(y<x);
    }
    const counts={
      cellMm:b.pitch,better,worse,same:a.total-better-worse,
      correctTwice:table.correct.correct,wrongTwice:table.wrong.wrong,unreadTwice:table.unread.unread,
      fromAtoB:table
    };
    return {counts,changes,repeated};
  }

  root.VidaRead = { compare, measure, layout, score, analyze, summary, minSampling, cut };
})(globalThis);
