"""Compare CIRM and frozen existing method choices on the canonical test80 IDs.

python -m baselines.cirm.compare --scores base=... cirm=... ta=... --output comparison.json
Each file must contain exactly one method's raw RM-Bench rows. Choose existing
methods on validation beforehand; this command never tunes using test scores.
"""
import argparse
import json
from pathlib import Path
from common.selection_protocol import load_split, prompt_cells, macro_on


def compare(paths, val_ids, test_ids):
    required=set(val_ids)|set(test_ids)
    if set(val_ids)&set(test_ids):
        raise ValueError('Validation/test overlap')
    result, reference_domains = {}, None
    for label,path in paths.items():
        rows=[json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        cells={}
        for r in rows:
            rid=r['id']
            if rid in cells:
                raise ValueError(f'{label}: duplicate ID {rid}; export one frozen method/configuration')
            if len(r['score_chosen'])!=3 or len(r['score_rejected'])!=3:
                raise ValueError('RM-Bench requires three chosen and three rejected scores')
            import numpy as np
            if not np.isfinite(r['score_chosen']+r['score_rejected']).all():
                raise ValueError('Nonfinite scores')
            cells[rid]=(r['domain'],prompt_cells(r['score_chosen'],r['score_rejected']))
        if not required.issubset(cells):
            raise ValueError(f'{label}: missing {len(required-set(cells))} canonical IDs')
        domains={i:cells[i][0] for i in required}
        if reference_domains is not None and reference_domains!=domains:
            raise ValueError('Domain mismatch between methods')
        reference_domains=domains
        result[label]={'validation':macro_on(cells,val_ids),'test80':macro_on(cells,test_ids)}
    if 'base' not in result:
        raise ValueError('Include base scores from the same checkpoint/tokenization run')
    for label,r in result.items():
        r['test_delta_pp']={k:100*(v-result['base']['test80'][k]) for k,v in r['test80'].items()}
    return {'selection':'externally frozen; no test tuning','n_val':len(val_ids),
            'n_test':len(test_ids),'methods':result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',nargs='+',required=True,help='name=raw.jsonl')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    paths=dict(s.split('=',1) for s in args.scores)
    if len(paths)!=len(args.scores):
        p.error('Duplicate method names')
    result=compare(paths,*load_split())
    with args.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
