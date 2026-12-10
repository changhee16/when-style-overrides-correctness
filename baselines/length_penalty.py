#!/usr/bin/env python3

import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import rebuttal_length_matched as io
from common.selection_protocol import macro_on, prompt_cells, select

GRID = [0.] + [m * 10.**e for e in range(-6, -1) for m in (1, 2, 5)]
OUT = ROOT / 'results/length_penalty'


def cells_at(scores, lengths, coefficient):
    return {k[1]: (k[0], prompt_cells((s-coefficient*lengths[k])[:3],
                                    (s-coefficient*lengths[k])[3:]))
            for k, s in scores.items()}


def direct_metrics(scores, lengths, coefficient, ids):
    """Independent vectorized 3x3 ranking check, including per-domain results."""
    groups = {}
    diff = np.arange(3)[None, :] - np.arange(3)[:, None]
    for k, s in scores.items():
        if k[1] not in ids:
            continue
        a = s - coefficient*lengths[k]
        groups.setdefault(k[0], []).append(a[:3, None] > a[None, 3:])
    domains = {}
    for g, wins in groups.items():
        arr = np.asarray(wins)
        values = {name: float(arr[:,mask].mean()) for name,mask in
                  [('easy',diff<0),('normal',diff==0),('hard',diff>0)]}
        values['avg'] = float(arr.mean())
        domains[g] = values
    metrics = {k:float(np.mean([v[k] for v in domains.values()]))
               for k in ['easy','normal','hard','avg']}
    return metrics, domains


def main():
    OUT.mkdir(exist_ok=True)
    protocol = {'formula':'raw_reward - lambda * len(response)',
                'length_unit':'Unicode characters, including whitespace and Markdown; prompt excluded',
                'grid':GRID, 'published_lambda':.001,'preservation_tolerance_pp':1,
                'selection':'Maximize validation domain-macro Hard subject to Easy and Normal >= validation Base - .01',
                'tie_break':'smallest lambda','zero_candidate':'included; no constraint relaxation needed',
                'split':'results/analysis/rmbench_split_v1.json',
                'normalization':'none','test_candidates':'0, .001 and validation-selected lambda only'}
    protocol_path = OUT/'protocol.json'
    if protocol_path.exists() and io.read_json(protocol_path) != protocol:
        raise ValueError('Protocol changed: use a separate experiment directory')
    protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
    io.record_source(protocol_path)
    manifest = io.read_json(ROOT/'configs/paper/aaai2027/table1_sources.json')
    ref = {(r['model'],r['method']):r for r in csv.DictReader(io.record_source(ROOT/manifest['reference']).open())}
    split = io.read_json(ROOT/protocol['split'])
    val, test = set(split['val_ids']), set(split['test_ids'])
    assert len(val)==266 and len(test)==1061 and not val & test
    data = io.index_rows(io.read_rows(ROOT/'results/cirm/global_clean_seed0_20260917/rmbench.jsonl'),'rmbench')
    assert {k[1] for k in data} == val | test and len(data)==1327
    lengths = {k:np.asarray([len(t) for t in row['chosen']+row['rejected']],dtype=float) for k,row in data.items()}
    assert all(a.shape==(6,) and (a>0).all() for a in lengths.values())
    result = {'protocol':protocol,'models':{}}
    summary, grid_rows, audit_rows = [], [], []
    for model in manifest['models']:
        key=model['id']
        scores=io.score_rows(ROOT/f'results/a6000/projection_eval/{key}_cross_orth_svd_base_rmbench_rmbench.raw.jsonl','base',data,'rmbench')
        # Only validation records enter hyperparameter selection.
        v_scores={k:s for k,s in scores.items() if k[1] in val}
        sweep={f'{a:.12g}':cells_at(v_scores,lengths,a) for a in GRID}
        base_val=macro_on(sweep['0'],sorted(val))
        picked,tolerance=select(sweep,base_val,sorted(val))
        selected=float(picked)
        assert tolerance==1
        val_sweep=[]
        for tag,cells in sweep.items():
            metrics=macro_on(cells,sorted(val))
            direct,_=direct_metrics(v_scores,lengths,float(tag),val)
            np.testing.assert_allclose(list(metrics.values()),list(direct.values()),rtol=0,atol=1e-12)
            feasible=all(metrics[k]>=base_val[k]-.01 for k in ['easy','normal'])
            row={'lambda':float(tag),'feasible':feasible,'selected':tag==picked,'metrics':metrics}
            val_sweep.append(row)
            grid_rows.append({'model':key,'lambda':float(tag),'feasible':feasible,'selected':tag==picked,
                              **{k:100*v for k,v in metrics.items()}})
        independently_selected=min((r for r in val_sweep if r['feasible']),key=lambda r:(-r['metrics']['hard'],r['lambda']))
        assert independently_selected['lambda']==selected
        obj={'label':model['label'],'selected_lambda':selected,'tolerance_pp':tolerance,
             'validation_sweep':val_sweep,'settings':{}}
        for setting,coefficient in [('base',0.),('fixed_0.001',.001),('selected',selected)]:
            cells=cells_at(scores,lengths,coefficient)
            metrics=macro_on(cells,sorted(test))
            direct,domains=direct_metrics(scores,lengths,coefficient,test)
            np.testing.assert_allclose(list(metrics.values()),list(direct.values()),rtol=0,atol=1e-12)
            paper=ref[key,'base' if setting=='base' else 'lp']
            differences={k:100*v-float(paper[k]) for k,v in metrics.items()}
            reproduced=all(abs(v)<=.00500001 for v in differences.values())
            if setting=='base' and not reproduced:
                raise ValueError(f'Base paper reproduction failed: {key} {differences}')
            obj['settings'][setting]={'lambda':coefficient,'val20':macro_on(cells,sorted(val)),
                                      'test80':metrics,'test80_domains':domains,
                                      'paper_reference':{k:float(paper[k]) for k in metrics},
                                      'difference_from_reported_lp_or_base_pp':differences,
                                      'matches_paper_rounding':reproduced if setting!='selected' else None}
            summary.append({'model':key,'label':model['label'],'setting':setting,'lambda':coefficient,
                            **{k:100*v for k,v in metrics.items()}})
            if setting=='fixed_0.001':
                audit_rows.append({'model':key,'matches_paper_rounding':reproduced,**differences})
        # Keep explicit before/after deltas to avoid confusing them with gains over Base.
        obj['selected_minus_base_pp']={k:100*(obj['settings']['selected']['test80'][k]-obj['settings']['base']['test80'][k]) for k in base_val}
        obj['selected_minus_fixed_pp']={k:100*(obj['settings']['selected']['test80'][k]-obj['settings']['fixed_0.001']['test80'][k]) for k in base_val}
        result['models'][key]=obj
        print(key,'lambda',selected,'paper_match',obj['settings']['fixed_0.001']['matches_paper_rounding'],
              'fixed_diff_pp',obj['settings']['fixed_0.001']['difference_from_reported_lp_or_base_pp'],flush=True)
        with (OUT/f'{key}_response_scores.jsonl').open('w') as f:
            for k in sorted(scores):
                s=scores[k];l=lengths[k]
                f.write(json.dumps({'group':k[0],'id':k[1],'split':'validation' if k[1] in val else 'test',
                                    'chars':l.astype(int).tolist(),'base':s.tolist(),
                                    'lp_0.001':(s-.001*l).tolist(),'lp_selected':(s-selected*l).tolist()})+'\n')
    for p in [Path(__file__),ROOT/'common/selection_protocol.py',ROOT/'common/rebuttal_length_matched.py']:
        io.record_source(p)
    result['sources']=io.SOURCES
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    for name,records in [('summary.csv',summary),('validation_sweep.csv',grid_rows),('paper_reproduction.csv',audit_rows)]:
        with (OUT/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    report(result)


def report(result):
    lines=['# Character LP: fixed formula, validation selection','',
           '**The formula is identical under every condition: `raw reward - lambda x response character count`.** It does not use word count or z-scores. No training/inference/downloads -- only the stored scores and response text are used.','',
           '## Protocol','',
           '- Fixed split: validation 266 prompts / held-out 1,061 prompts. Held-out 9,549 pairs.',
           '- Shared grid (fixed in protocol.json before results were seen): '+', '.join(f'{a:g}' for a in GRID)+'.',
           '- Maximizes Hard subject to Easy/Normal each staying within 1pp of Base on validation. Ties go to the smaller lambda. lambda=0 is included, so there is no constraint relaxation.',
           '- Test is not used for selection; only Base, lambda=0.001, and the selected lambda are evaluated on it. 5-domain macro and an equally weighted E/N/H Avg. A tie counts as a failure.',
           '- Cross-checked the validation metric and final test metric of all 16 candidates against an independent, vectorized 3x3 computation.',
           '- The paper-reproduction criterion is agreement with the two-decimal transcribed value to within 0.005pp. Even if lambda=0.001 disagrees, the grid or metric is not changed to force a match.','',
           '## λ=0.001 paper reproduction','',
           '| Model | Easy: paper → recomputed | Normal | Hard | Avg | Reproduced |',
           '|---|---:|---:|---:|---:|---|']
    for o in result['models'].values():
        a=o['settings']['fixed_0.001']
        cells=[f"{a['paper_reference'][k]:.2f} → {100*a['test80'][k]:.2f}" for k in ['easy','normal','hard','avg']]
        lines.append('| '+' | '.join([o['label'],*cells,'Yes' if a['matches_paper_rounding'] else 'NO'])+' |')
    lines+=['','## Base, fixed LP, selected LP and reported interventions','',
            "LP's two rows use the same formula, the same raw score, and the same character length. The TA/Probe rows are the paper's transcribed values and were not re-selected or recomputed here.",'',
            '| Model | Method | λ | Easy | Normal | Hard | Avg |','|---|---|---:|---:|---:|---:|---:|']
    ref={(r['model'],r['method']):r for r in csv.DictReader((ROOT/'configs/paper/aaai2027/table1_reference.csv').open())}
    for key,o in result['models'].items():
        for setting,label in [('base','Base'),('fixed_0.001','LP fixed (recomputed)'),('selected','LP selected')]:
            a=o['settings'][setting]
            lines.append('| '+' | '.join([o['label'],label,f"{a['lambda']:g}",*[f"{100*a['test80'][k]:.2f}" for k in ['easy','normal','hard','avg']]])+' |')
        for method,label in [('ta','TA (reported)'),('base_probe','Base+Probe (reported)'),('ta_probe','TA+Probe (reported)')]:
            lines.append('| '+' | '.join([o['label'],label,'—',*[ref[key,method][k] for k in ['easy','normal','hard','avg']]])+' |')
    lines+=['','## Validation preservation at selected λ','',
            '| Model | Selected λ | ΔEasy | ΔNormal | ΔHard | Feasible grid candidates |','|---|---:|---:|---:|---:|---:|']
    for o in result['models'].values():
        v=o['settings']['selected']['val20'];b=o['settings']['base']['val20']
        lines.append('| '+' | '.join([o['label'],f"{o['selected_lambda']:g}",*[f"{100*(v[k]-b[k]):+.4f}" for k in ['easy','normal','hard']],str(sum(x['feasible'] for x in o['validation_sweep']))])+' |')
    lines+=['','## Interpretation and provenance','',
            'This result is a new analysis, separate from the existing word/z-score LP*. It is not compared directly against the existing LP* coefficient. The validation preservation used to select the coefficient is not presented as a guarantee of held-out preservation. The selected value is conditional on the declared grid and does not mean it is optimal over the full continuous range of lambda.',
            "For a model whose paper numbers do not reproduce, do not conclude that the paper-LP-to-selected-LP difference is purely the coefficient's effect. Comparing the recomputed lambda=0.001 against the selected lambda on the same inputs is a comparison that changes only the coefficient. Any disagreement with the original numbers is disclosed separately.",
            'The input and code SHA-256, the full validation sweep, per-domain results, and per-response scores are stored in this directory.',
            'Reproduction: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python baselines/length_penalty.py`','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
