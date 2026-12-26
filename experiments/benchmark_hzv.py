"""Reproducible factorial HZV experiments. See docs/research/HZV-LEGO-RESEARCH.md.

BD-rate: Herglotz et al., IEEE TIP 2024, doi:10.1109/TIP.2023.3346695.
Timings are whole CLI processes, separate from evaluation, randomized per repeat.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.vida.bench import generate_corpus, evaluate_y4m

FLAGS = ['HZ_EXPERIMENT_RD_CONTEXT', 'HZ_EXPERIMENT_RICE_COST', 'HZ_EXPERIMENT_COPY_ELISION']
CONFIGS = {('_'.join(n for n, b in zip(['rd','rice','copy'], bits) if b) or 'baseline'): bits
           for bits in itertools.product((0, 1), repeat=3)}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run_measured(command, log_dir, label):
    """wait4 reports this child's peak RSS, not a cumulative previous-child maximum."""
    log_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with (log_dir/(label+'.stdout')).open('wb') as out, (log_dir/(label+'.stderr')).open('wb') as err:
        proc = subprocess.Popen(list(map(str, command)), stdout=out, stderr=err, cwd=ROOT)
        if hasattr(os, 'wait4'):
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            rss = usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
            cpu = usage.ru_utime + usage.ru_stime
        else:
            proc.wait(); rss = cpu = None
    result = dict(command=list(map(str, command)), seconds=time.perf_counter()-start,
                  max_rss_bytes=rss, cpu_seconds=cpu, returncode=proc.returncode)
    if proc.returncode:
        raise RuntimeError(f'{label}: {result}\n'+(log_dir/(label+'.stderr')).read_text(errors='replace'))
    return result

def bd_rate(base, candidate):
    """PCHIP integral of ln(rate) over the shared PSNR interval; never extrapolate.

    Non-monotone curves are reported as not comparable, not silently repaired.
    Four distinct points required by this experiment's predeclared protocol.
    """
    from scipy.interpolate import PchipInterpolator
    curves=[]
    for points in (base, candidate):
        vals=sorted((float(p['psnr_y']), float(p['file_bytes'])) for p in points
                    if p['psnr_y'] is not None and math.isfinite(p['psnr_y']) and p['file_bytes']>0)
        if len(vals)<4 or any(a[0]>=b[0] or a[1]>=b[1] for a,b in zip(vals,vals[1:])):
            return dict(status='not_comparable', reason='need four distinct strictly monotone points')
        curves.append(vals)
    lo=max(c[0][0] for c in curves); hi=min(c[-1][0] for c in curves)
    if hi<=lo: return dict(status='not_comparable', reason='no shared quality interval')
    integrals=[]
    for c in curves:
        p=PchipInterpolator([x for x,y in c], [math.log(y) for x,y in c], extrapolate=False)
        integrals.append(float(p.integrate(lo,hi)))
    return dict(status='ok', percent=100*math.expm1((integrals[1]-integrals[0])/(hi-lo)),
                psnr_interval=[lo,hi], interpolation='PCHIP log(bytes), no extrapolation')

def summarize(rows):
    result={'comparisons':[], 'bd_rate':[], 'scope':'procedural SDR corpus; not natural video or GPU throughput'}
    lookup={(r['clip'],r['mode'],r['q'],r['variant']):r for r in rows}
    for r in rows:
        if r['variant']=='baseline': continue
        b=lookup.get((r['clip'],r['mode'],r['q'],'baseline'))
        if not b: continue
        bt=statistics.median(x['encode']['seconds'] for x in b['timings'])
        rt=statistics.median(x['encode']['seconds'] for x in r['timings'])
        result['comparisons'].append(dict(clip=r['clip'],split=r['split'],mode=r['mode'],q=r['q'],variant=r['variant'],
             bytes_delta_percent=100*(r['file_bytes']/b['file_bytes']-1),
             encode_time_delta_percent=100*(rt/bt-1),
             psnr_y_delta_db=None if r['metrics']['psnr_y'] is None or b['metrics']['psnr_y'] is None else r['metrics']['psnr_y']-b['metrics']['psnr_y'],
             byte_identical=r['sha256']==b['sha256']))
    for clip in sorted({r['clip'] for r in rows}):
        for variant in sorted({r['variant'] for r in rows if r['variant']!='baseline'}):
            groups=[]
            for v in ('baseline',variant):
                groups.append([dict(psnr_y=r['metrics']['psnr_y'],file_bytes=r['file_bytes']) for r in rows
                               if r['clip']==clip and r['variant']==v and r['mode']=='v20'])
            if groups[1]:
                result['bd_rate'].append(dict(clip=clip,variant=variant,**bd_rate(*groups)))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'experiment-results')
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--width',type=int,default=256)
    ap.add_argument('--frames',type=int,default=8)
    ap.add_argument('--repeats',type=int,default=5)
    ap.add_argument('--qualities',type=int,nargs='+',default=[45,65,80,92])
    ap.add_argument('--variants',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    ap.add_argument('--splits',nargs='+',default=['dev','exam'])
    ap.add_argument('--external',action='store_true',help='also measure x264 and FFV1, identical input samples')
    ap.add_argument('--skip-build',action='store_true')
    args=ap.parse_args()
    if args.repeats<1: ap.error('repeats must be positive')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    log=args.out/'logs'; builds=args.out/'builds'; media=args.out/'media';media.mkdir(exist_ok=True)
    # Freeze inputs before any encoder is run. Parameters are not tuned on exam.
    if args.manifest:
        manifest=json.loads(args.manifest.read_text())
    else:
        generated=generate_corpus(args.out/'corpus',width=args.width,frames=args.frames,splits=tuple(args.splits))
        manifest=json.loads(Path(generated).read_text()) if isinstance(generated,(str,Path)) else generated
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    srcs=sorted((ROOT/'portable/src').glob('*'))+sorted((ROOT/'portable/include').glob('*'))
    environment=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),
         upstream_commit='144812cfa0ea0bb43912291c82ad47fd2d6fb94f',
         compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],
         python=sys.version,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in srcs if p.is_file()},
         cpu_info=Path('/proc/cpuinfo').read_text().split('\n\n')[0] if Path('/proc/cpuinfo').exists() else None,
         configurations=CONFIGS,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
         timing='Whole CLI wall time including process startup and file I/O; one warmup; randomized repeat order; metrics outside timed processes.',
         comparison='fixed portable scalar CPU implementation; no CUDA measurements')
    (args.out/'environment.json').write_text(json.dumps(environment,indent=2))
    variants=list(dict.fromkeys(['baseline',*args.variants]))
    environment['builds']={}
    from importlib.metadata import version
    environment['packages']={p:version(p) for p in ['numpy','scipy','scikit-image','Pillow']}
    environment['node']=subprocess.check_output(['node','--version'],text=True).strip()
    for variant in variants:
        defs=' '.join(f'-D{f}={v}' for f,v in zip(FLAGS,CONFIGS[variant]))
        provenance=builds/variant/'provenance.json'
        if not args.skip_build:
            run_measured(['make','-C','portable','-j2',f'BUILD_DIR={builds/variant}',f'CPPFLAGS={defs}','all'],log,'build-'+variant)
            provenance.write_text(json.dumps(dict(source_sha256=environment['source_sha256'],flags=defs,
                binary_sha256=sha(builds/variant/'hz')),indent=2))
        saved=json.loads(provenance.read_text())
        if saved['source_sha256']!=environment['source_sha256'] or saved['flags']!=defs or saved['binary_sha256']!=sha(builds/variant/'hz'):
            raise ValueError('Build provenance mismatch: '+variant+'; rebuild in a fresh output directory')
        environment['builds'][variant]=saved
    baseline=builds/'baseline/hz'
    rows=[];rng=random.Random(20261226)
    ffmpeg_version=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0] if args.external else None
    environment['ffmpeg']=ffmpeg_version
    (args.out/'environment.json').write_text(json.dumps(environment,indent=2))
    for clip in manifest['clips']:
        if clip['split'] not in args.splits: continue
        inp=Path(clip['y4m']); ident=clip['id'];meta=clip['metadata']
        for mode,qs in [('l20',[0]),('v20',args.qualities)]:
            for q in qs:
                current={}
                jobs=list(variants)
                if args.external: jobs+=['ffv1'] if mode=='l20' else ['x264']
                def commands(variant):
                    ext=variant in ('ffv1','x264'); suffix='.mkv' if ext else '.hzv'
                    dest=media/f'{ident}-{mode}-{q}-{variant}{suffix}'
                    dec=media/f'{ident}-{mode}-{q}-{variant}.y4m'
                    if ext:
                        codec=['-c:v','ffv1','-level','3'] if variant=='ffv1' else ['-c:v','libx264','-preset','medium','-crf',str({45:36,65:30,80:24,92:18}.get(q,28))]
                        enc=['ffmpeg','-y','-v','error','-i',inp,'-an',*codec,'-threads','1','-fflags','+bitexact','-flags:v','+bitexact','-map_metadata','-1','-pix_fmt','yuv420p','-color_range','pc',dest]
                        dcmd=['ffmpeg','-y','-v','error','-threads','1','-i',dest,'-an','-pix_fmt','yuv420p','-f','yuv4mpegpipe',dec]
                    else:
                        enc=[builds/variant/'hz','video','encode',inp,dest,'--mode',mode,'--gop','4','--sub-gop','4']
                        if q: enc+=['--quality',str(q)]
                        # All experimental outputs are decoded by the unchanged baseline decoder.
                        dcmd=[baseline,'video','decode',dest,dec]
                    return dest,dec,enc,dcmd
                # Repeat zero is warmup and excluded, including metrics.
                for rep in range(args.repeats+1):
                    order=jobs[:];rng.shuffle(order)
                    for variant in order:
                        dest,dec,enc,dcmd=commands(variant)
                        label=f'{ident}-{mode}-{q}-{variant}-r{rep}'
                        e=run_measured(enc,log,label+'-enc'); d=run_measured(dcmd,log,label+'-dec')
                        digest=sha(dest)
                        if variant not in current:
                            current[variant]=dict(clip=ident,split=clip['split'],family=clip['family'],mode=mode,q=q,
                              variant=variant,file_bytes=dest.stat().st_size,sha256=digest,timings=[],metrics=None,
                              frames=clip['frames'],fps=clip['fps'],baseline_decoder=not variant in ('ffv1','x264'))
                        elif current[variant]['sha256']!=digest:
                            raise AssertionError(f'Non-deterministic encoded output: {label}')
                        if rep: current[variant]['timings'].append(dict(repeat=rep,encode=e,decode=d))
                for variant in jobs:
                    dest,dec,_,_=commands(variant)
                    r=current[variant];r['metrics']=evaluate_y4m(inp,dec,meta)
                    if mode=='l20' and not r['metrics']['exact']:
                        raise AssertionError(f'Lossless mismatch: {ident} {variant}')
                    if variant in CONFIGS:
                        bits=CONFIGS[variant]
                        control=current['baseline']
                        if not bits[0] and not bits[1] and r['sha256']!=control['sha256']:
                            raise AssertionError('copy-only variant changed bitstream')
                        if mode=='l20' and bits[1] and r['file_bytes']>control['file_bytes']:
                            raise AssertionError('Rice cost selection increased file bytes')
                    rows.append(r)
                    print(f'{ident} {mode} q={q} {variant}: {r["file_bytes"]} B, PSNR={r["metrics"]["psnr_y"]}, enc={statistics.median(t["encode"]["seconds"] for t in r["timings"]):.4f}s',flush=True)
                (args.out/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    summary=summarize(rows)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('Results:',args.out)

if __name__=='__main__': main()
