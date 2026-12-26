"""Longer, isolated CPU timing for COPY_ELISION; no metrics inside timer."""
import argparse
import json
import random
import statistics
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.benchmark_hzv import run_measured, sha
from experiments.vida import generate_corpus

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--builds',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--repeats',type=int,default=11)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    manifest=generate_corpus(args.out/'corpus',width=512,frames=24,splits=('exam',))
    bins={v:(args.builds/v/'hz').resolve() for v in ['baseline','copy']}
    rng=random.Random(519320);records=[];summaries=[]
    for clip in manifest['clips']:
        pairs=[];digests={}
        for repeat in range(args.repeats+2):
            pair={};order=list(bins);rng.shuffle(order)
            for v in order:
                dest=args.out/(clip['id']+'-'+v+'.hzv')
                cmd=[bins[v],'video','encode',clip['y4m'],dest,'--mode','v20','--quality','80','--gop','12']
                timing=run_measured(cmd,args.out/'logs',f'{clip["id"]}-{v}-{repeat}')
                digests[v]=sha(dest)
                pair[v]=timing
            assert digests['baseline']==digests['copy'],'COPY changed the bitstream'
            if repeat>=2:
                pairs.append(pair);records.append(dict(clip=clip['id'],repeat=repeat-1,pair=pair,sha256=digests['baseline']))
        ratios=[p['copy']['seconds']/p['baseline']['seconds']-1 for p in pairs]
        summaries.append(dict(clip=clip['id'],time_delta_percent=100*statistics.median(ratios),
            min_pair_percent=100*min(ratios),max_pair_percent=100*max(ratios),
            baseline_median_seconds=statistics.median(p['baseline']['seconds'] for p in pairs),
            copy_median_seconds=statistics.median(p['copy']['seconds'] for p in pairs),
            all_byte_identical=True))
        print(summaries[-1],flush=True)
    result=dict(scope='512x512 grayscale procedural, 24frames, GOP12, q80, scalar CPU, CLI wall time',
        warmups=2,repeats=args.repeats,seed=519320,binary_sha256={v:sha(p) for v,p in bins.items()},
        summary=summaries,records=records,manifest=manifest,
        note='Pair min/max is observed variation, not confidence interval or proof of general speedup.')
    (args.out/'copy-results.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
