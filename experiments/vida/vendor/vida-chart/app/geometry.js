// Geometría sin consultar el patrón de respuestas. Se puede usar en navegador y en Node.
(function (root) {
  'use strict';

  const clamp = (x, low, high) => Math.min(high, Math.max(low, x));
  const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
  function quantile(xs, q) {
    const s = Array.from(xs).sort((a, b) => a - b);
    const p = (s.length - 1) * q, i = Math.floor(p);
    return s[i] + (p - i) * ((s[i + 1] ?? s[i]) - s[i]);
  }
  const median = xs => quantile(xs, .5);
  const distance = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  const cross = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

  // El centro del primer píxel es (0,0). Entre centros interpolamos los cuatro vecinos.
  function pixel(im, x, y) {
    const { width: w, height: h, data: v } = im;
    if (!(x >= 0 && y >= 0 && x < w - 1 && y < h - 1)) return NaN;
    const i = x | 0, j = y | 0, k = i + j * w;
    const a = x - i, b = y - j;
    return (1 - b) * (v[k] + a * (v[k + 1] - v[k])) +
      b * (v[k + w] + a * (v[k + w + 1] - v[k + w]));
  }

  // Una homografía es la transformación que lleva los cuatro puntos del papel
  // a los cuatro de la foto. Los dos últimos coeficientes recogen la perspectiva.
  function homography(source, dest) {
    const rows = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = source[i], [u, v] = dest[i];
      rows.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u]);
      rows.push([0, 0, 0, x, y, 1, -v * x, -v * y, v]);
    }
    for (let i = 0; i < 8; i++) {
      let best = i;
      for (let j = i + 1; j < 8; j++) {
        if (Math.abs(rows[j][i]) > Math.abs(rows[best][i])) best = j;
      }
      [rows[i], rows[best]] = [rows[best], rows[i]];
      const r = rows[i], pivot = r[i];
      if (Math.abs(pivot) < 1e-10) return null;
      for (let k = i; k <= 8; k++) r[k] /= pivot;
      for (let j = 0; j < 8; j++) {
        if (i === j) continue;
        const m = rows[j][i];
        for (let k = i; k <= 8; k++) rows[j][k] -= r[k] * m;
      }
    }
    return rows.map(r => r[8]);
  }
  function project(h, x, y) {
    const z = h[6] * x + h[7] * y + 1;
    return [(h[0] * x + h[1] * y + h[2]) / z, (h[3] * x + h[4] * y + h[5]) / z];
  }
  function reader(im, h) {
    return (x, y) => {
      const z = h[6] * x + h[7] * y + 1;
      return pixel(im, (h[0] * x + h[1] * y + h[2]) / z, (h[3] * x + h[4] * y + h[5]) / z);
    };
  }
  function scaleAt(h, x, y) {
    return [distance(project(h, x - .5, y), project(h, x + .5, y)),
      distance(project(h, x, y - .5), project(h, x, y + .5))];
  }

  // El barrido de componentes se limita a una vista reducida.
  // La medición y el refinamiento de los cuatro centros usan la foto original.
  function reduce(im) {
    const step = Math.max(1, Math.ceil(Math.max(im.width, im.height) / 1500));
    if (step === 1) return { ...im, step };
    const width = Math.floor(im.width / step), height = Math.floor(im.height / step);
    const data = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        let sum = 0;
        for (let j = 0; j < step; j++) {
          const start = (y * step + j) * im.width + x * step;
          for (let i = 0; i < step; i++) sum += im.data[start + i];
        }
        data[y * width + x] = Math.round(sum / (step * step));
      }
    }
    return { width, height, data, step };
  }

  function range(im) {
    const hist = new Uint32Array(256);
    for (let i = 0; i < im.data.length; i++) hist[im.data[i]]++;
    function pct(q) {
      let goal = im.data.length * q;
      for (let i = 0; i < 256; i++) if ((goal -= hist[i]) <= 0) return i;
      return 255;
    }
    return [pct(.012), pct(.985)];
  }

  function mask(im, cutoff) {
    const { width: w, height: h, data } = im;
    const out = new Uint8Array(data.length);
    if (cutoff != null) {
      for (let i = 0; i < data.length; i++) out[i] = +(data[i] < cutoff);
      return out;
    }
    // Un promedio local conserva las marcas que quedan bajo una sombra.
    const stride = w + 1, table = new Uint32Array(stride * (h + 1));
    for (let y = 1; y <= h; y++) {
      let row = 0;
      for (let x = 1; x <= w; x++) {
        row += data[(y - 1) * w + x - 1];
        table[y * stride + x] = row + table[(y - 1) * stride + x];
      }
    }
    const radius = Math.round(Math.max(w, h) / 45);
    for (let y = 0; y < h; y++) {
      const top = Math.max(0, y - radius), bottom = Math.min(h, y + radius + 1);
      for (let x = 0; x < w; x++) {
        const left = Math.max(0, x - radius), right = Math.min(w, x + radius + 1);
        const sum = table[bottom * stride + right] - table[top * stride + right] -
          table[bottom * stride + left] + table[top * stride + left];
        const local = sum / ((right - left) * (bottom - top));
        out[y * w + x] = +(data[y * w + x] < local * .85 - 5);
      }
    }
    return out;
  }
  const square = [[-7,-7],[7,-7],[7,7],[-7,7]];
  function frame(read, x, y) {
    const black = [], white = [], inner = [];
    for (let j = -3; j <= 3; j++) {
      for (let i = -3; i <= 3; i++) {
        const v = read(x + 2 * i, y + 2 * j);
        if (!Number.isFinite(v)) return null;
        const k = Math.max(Math.abs(i), Math.abs(j));
        if (k === 3) black.push(v);
        else if (k === 2) white.push(v);
        else inner.push(v);
      }
    }
    const lo = median(black), hi = median(white), contrast = hi - lo;
    if (contrast < 36) return null;
    const cut = (lo + hi) / 2;
    const missed = black.filter(v => v > cut).length + white.filter(v => v < cut).length;
    return { lo, hi, missed, inner, code: inner.map(v => +(v < cut)).join('') };
  }
  const hamming = (a, b) => {
    let different = 0;
    for (let i = 0; i < a.length; i++) different += +(a[i] !== b[i]);
    return different;
  };
  function rotations(symbol) {
    const list = [];
    let s = symbol.join('');
    for (let j = 0; j < 4; j++) {
      list.push(s);
      s = [6,3,0,7,4,1,8,5,2].map(k => s[k]).join('');
    }
    return [...new Set(list)];
  }

  // Encontrar contornos oscuros con marco cuadrado, hueco blanco y símbolo 3 × 3.
  function detect(im, small, cutoff, symbols) {
    const { width: w, height: h, step } = small;
    const ink = mask(small, cutoff);
    const queue = new Int32Array(ink.length);
    const options = symbols.map(rotations);
    const maxDim = Math.max(w, h) * .135;
    const found = [];
    for (let first = 0; first < ink.length; first++) {
      if (!ink[first]) continue;
      let minX = w, maxX = 0, minY = h, maxY = 0, sx = 0, sy = 0;
      let count = 1;
      queue[0] = first;
      ink[first] = 0;
      for (let i = 0; i < count; i++) {
        const p = queue[i], x = p % w, y = (p / w) | 0;
        minX = Math.min(x, minX); maxX = Math.max(x, maxX);
        minY = Math.min(y, minY); maxY = Math.max(y, maxY);
        sx += x; sy += y;
        if (x > 0 && ink[p-1]) { queue[count++] = p-1; ink[p-1] = 0; }
        if (x < w-1 && ink[p+1]) { queue[count++] = p+1; ink[p+1] = 0; }
        if (y > 0 && ink[p-w]) { queue[count++] = p-w; ink[p-w] = 0; }
        if (y < h-1 && ink[p+w]) { queue[count++] = p+w; ink[p+w] = 0; }
      }
      const bw = maxX-minX+1, bh = maxY-minY+1;
      const density = count / (bw * bh);
      if (bw < 14 || bh < 14 || Math.max(bw, bh) > maxDim || bw/bh < .50 || bw/bh > 2 ||
          minX === 0 || minY === 0 || maxX === w-1 || maxY === h-1 || density < .135 || density > .78) continue;

      const cx = sx/count, cy = sy/count;
      let edge = 0, vx = 0, vy = 0;
      for (let k = 0; k < count; k++) {
        const dx = queue[k] % w - cx, dy = ((queue[k]/w)|0) - cy;
        if (dx*dx+dy*dy > edge) { edge = dx*dx+dy*dy; vx = dx; vy = dy; }
      }
      // Los extremos en las dos diagonales dan una primera estimación de las esquinas.
      const far = [-Infinity,-Infinity,-Infinity,-Infinity], corners = new Array(4);
      for (let k = 0; k < count; k++) {
        const x = queue[k]%w, y = (queue[k]/w)|0;
        const u = (x-cx)*vx + (y-cy)*vy, v = (y-cy)*vx - (x-cx)*vy;
        const projections = [u, v, -u, -v];
        for (let j = 0; j < 4; j++) {
          if (projections[j] > far[j]) {
            far[j] = projections[j];
            corners[j] = [(x+.5)*step-.5, (y+.5)*step-.5];
          }
        }
      }
      const h0 = homography(square, corners);
      if (!h0) continue;
      const f = frame(reader(im, h0), 0, 0);
      if (!f || f.missed > 6) continue;
      const costs = options.map(variants => Math.min(...variants.map(s => hamming(f.code,s))));
      if (Math.min(...costs) > 2) continue;
      found.push({ center: project(h0,0,0), width: distance(corners[0], corners[2])/Math.SQRT2,
        costs, missed: f.missed });
      if (found.length > 64) break;
    }
    return found;
  }

  function refine(im, h, marks) {
    let map = h;
    for (let pass = 0; pass < 2; pass++) {
      const read = reader(im, map);
      const points = [];
      for (const [x,y] of marks) {
        const f = frame(read, x, y);
        if (!f || f.missed > 8) return null;
        const cut = (f.lo + f.hi) / 2;
        const shifts = [];
        for (const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
          const offsets = [];
          for (let j = -5; j <= 5; j++) {
            const at = t => read(x + dx*(7+t) - dy*j, y + dy*(7+t) + dx*j);
            let prior = at(-1.35), best = Infinity;
            for (let k = 1; k <= 18; k++) {
              const t = -1.35 + .15*k;
              const v = at(t);
              if (prior <= cut && v > cut) {
                const edge = t - .15*(v-cut)/(v-prior);
                if (Math.abs(edge) < Math.abs(best)) best = edge;
              }
              prior = v;
            }
            if (Number.isFinite(best)) offsets.push(best);
          }
          if (offsets.length < 6) return null;
          shifts.push(median(offsets));
        }
        const [right,left,bottom,top] = shifts;
        points.push(project(map, x+(right-left)/2, y+(bottom-top)/2));
      }
      map = homography(marks,points);
      if (!map) return null;
    }
    return map;
  }

  function inspect(im, h, marks, symbols) {
    const read = reader(im,h);
    const codes = marks.map(([x,y]) => frame(read,x,y));
    let score = 0;
    for (let i = 0; i < 4; i++) {
      const v = codes[i];
      if (!v || v.missed > 3) return null;
      const mistakes = hamming(v.code,symbols[i].join(''));
      if (mistakes > 1) return null;
      score += mistakes * 2 + v.missed;
    }
    // Comprobar la carta con parches distintos de los que se van a puntuar.
    const patch = (x,y) => median([-1,0,1].flatMap(j => [-1,0,1].map(i => read(x+i,y+j))));
    const c1 = patch(41,101.5) - patch(23,101.5);
    const c2 = patch(148,108) - patch(148,95);
    const ramp = Array.from({ length:11 }, (_,i) => patch(17.5+i*14.5,208));
    const c3 = ramp[0]-ramp[10];
    const contrast = median(codes.map(v => v.hi-v.lo));
    if (!(Math.min(c1,c2,c3) > Math.max(32,.30*contrast))) return null;
    if (ramp.filter((v,i) => i && v > ramp[i-1]+.08*contrast).length > 1) return null;
    return {
      h, score, ramp, marks: marks.map(([x,y]) => project(h,x,y)),
      blacks: codes.map(v=>v.lo), whites: codes.map(v=>v.hi)
    };
  }

  function choose(im, spec, found) {
    const lists = spec.marks.map((_,i) => found
      .filter(o => o.costs[i] <= 2 && o.costs[i] <= Math.min(...o.costs)+1)
      .sort((a,b) => (a.costs[i]-b.costs[i])*10+a.missed-b.missed).slice(0,4));
    const results = [];
    for (const a of lists[0]) for (const b of lists[1])
    for (const c of lists[2]) for (const d of lists[3]) {
      const group = [a,b,c,d];
      if (new Set(group).size !== 4) continue;
      const corners = group.map(o=>o.center);
      const signs = corners.map((p,i)=>Math.sign(cross(p,corners[(i+1)%4],corners[(i+2)%4])));
      if (!signs[0] || !signs.every(v=>v===signs[0])) continue;
      const size = corners.map((p,i)=>distance(p,corners[(i+1)%4]) / (i%2 ? 220 : 160));
      if (Math.min(...size) < 1.4 || Math.max(...size) > 2.4*Math.min(...size)) continue;
      const unit = mean(size);
      if (!group.every(o=>o.width > 7*unit && o.width < 23*unit)) continue;
      const rough = homography(spec.marks,corners);
      if (!rough) continue;
      const h = refine(im, rough, spec.marks);
      if (!h) continue;
      const result = inspect(im,h,spec.marks,spec.symbols);
      if (result) results.push(result);
    }
    return results.sort((a,b) => a.score-b.score)[0] ?? null;
  }

  function locate(im, spec) {
    if (!im || !Number.isInteger(im.width) || !Number.isInteger(im.height) ||
        im.data?.length !== im.width*im.height || im.width*im.height > 52000000) {
      return { error:'image' };
    }
    if (Math.min(im.width,im.height)<320 || Math.max(im.width,im.height)<450) return { error:'small' };
    const small = reduce(im);
    const [lo,hi] = range(small);
    if (hi-lo < 36) return { error:'contrast' };
    let count = 0;
    for (const cutoff of [(lo+hi)/2, null, lo+.34*(hi-lo), lo+.69*(hi-lo)]) {
      const points = detect(im,small,cutoff,spec.symbols);
      count = Math.max(count,points.length);
      const result = choose(im,spec,points);
      if (result) return result;
    }
    return { error: count >= 4 ? 'geometry' : 'marks' };
  }
  root.VidaGeometry = { pixel, project, reader, clamp, mean, median, quantile, homography, scaleAt, locate };
})(globalThis);
