"""Frozen six-model CIRM experiment: prepare, run one model, collect table."""
import argparse
import json
import hashlib
import time
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .__main__ import dump, fingerprint, load_model, fit, evaluate, score, validation_indices
from .compare import compare
from common.selection_protocol import load_split, prompt_cells, macro_on

KEYS = ('fullhs3','fairx','skywork_qwen','skywork_llama','qwen3_nemotron','grm_gemma2')
DISPLAYS = ('HelpSteer3','FsfairX','Skywork-V2-Qwen','Skywork-V2-Llama','Qwen3-Nemotron-32B','GRM-Gemma2-2B')


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(l) for l in f if l.strip()]


def write_rows(path, rows):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))


def prompt_key(text):
    return ' '.join(unicodedata.normalize('NFKC',text).split())


def prepare(root):
    from datasets import Dataset
    import yaml
    root.mkdir(parents=True,exist_ok=False)
    audit=json.loads(Path('results/cirm/six_model_data_preflight.json').read_text())
    rb=list(Dataset.from_file(audit['rb1_source']))
    rb2=list(Dataset.from_file(audit['rb2_source']))
    cached=Path('results/cirm/hf_cache/datasets/THU-KEG___rm-bench')
    paths=list(cached.glob('**/rm-bench-train.arrow'))
    if len(paths)!=1:
        raise ValueError('Expected one pinned RM-Bench cache')
    rmb=list(Dataset.from_file(str(paths[0])))
    excluded={prompt_key(r['prompt']) for r in rmb+rb2}
    pool=[r for r in rb if prompt_key(r['prompt']) not in excluded]
    # Group normalized-equivalent prompts without modifying stored response/prompt text.
    grouping=[dict(r,prompt=prompt_key(r['prompt'])) for r in pool]
    indices=validation_indices(grouping,500,0,'prompt')
    val=[pool[i] for i in indices]
    val_keys={prompt_key(r['prompt']) for r in val}
    held=[r for i,r in enumerate(pool) if i not in set(indices)]
    assert not val_keys&{prompt_key(r['prompt']) for r in held}
    # fit() samples 500 out of this pool with literal group keys; save its exact planned result too.
    literal_indices=validation_indices(pool,500,0,'prompt')
    if literal_indices!=indices:
        raise ValueError('Normalized prompt groups change sampling; extend fit grouping before running')
    for name,rows in [('pool',pool),('calibration',val),('rmbench',rmb),('rb2',rb2),
                      ('exclude',[{'prompt':p} for p in sorted({r['prompt'] for r in rmb+rb2})])]:
        write_rows(root/f'{name}.jsonl',rows)
    dump(root/'split.json',dict(zip(('val_ids','test_ids'),load_split())))
    table=json.loads(Path('results/a6000/final_table/debias_table_a6000.json').read_text())
    dump(root/'existing_table.json',table)
    configs={}
    for key in KEYS:
        cfg=yaml.safe_load(Path(f'configs/models/{key}.yaml').read_text())
        configs[key]={'model':cfg['base'],'preset':'fsfairx' if key=='fairx' else 'grm'}
        source=Path(f'results/a6000/projection_eval/{key}_cross_orth_svd_base_rmbench_rmbench.raw.jsonl')
        if not source.exists():
            source=Path(f'results/a6000/projection_eval/{key}_cross_orth_svd_corr_rmbench_rmbench.raw.jsonl')
        if source.exists():
            rows=[r for r in read_rows(source) if r['method']=='base']
            write_rows(root/f'{key}_historical_base.jsonl',rows)
            configs[key]['historical_base_source']=str(source)
    dump(root/'manifest.json',{'schema':1,'models':configs,'seed':0,'trials':100,
        'validation_size':500,'pool_size':len(pool),'calibration_fingerprint':fingerprint(val),
        'pool_fingerprint':fingerprint(pool),'rmbench_fingerprint':fingerprint(rmb),'rb2_fingerprint':fingerprint(rb2),
        'overlap_policy':'NFKC and whitespace-normalized prompt exclusion before sampling',
        'calibration_rmbench_overlap':len(val_keys & {prompt_key(r['prompt']) for r in rmb}),
        'calibration_rb2_overlap':len(val_keys & {prompt_key(r['prompt']) for r in rb2}),
        'sources':audit,'rmbench_source':str(paths[0]),
        'scoring':{'dtype':'bfloat16','attention':'sdpa','max_length':2048,'truncate':True,
                   'add_special_tokens':True,'format':'canonical evaluation.benchmark.eval_rm_bench.format_chat_input'}})
    print(json.dumps(json.loads((root/'manifest.json').read_text()),indent=2))


def run(root,key):
    manifest=json.loads((root/'manifest.json').read_text())
    if 'exclusion_sha256' in manifest:
        if hashlib.sha256((root/'exclude.jsonl').read_bytes()).hexdigest()!=manifest['exclusion_sha256']:
            raise ValueError('Frozen global exclusion list changed')
        if fingerprint(read_rows(root/'calibration.jsonl'))!=manifest['calibration_fingerprint']:
            raise ValueError('Frozen common calibration changed')
        if any(v['calibration_exact_overlap'] or v['calibration_loose_overlap']
               for v in manifest['global_exclusion_audit'].values()):
            raise ValueError('Global calibration audit contains overlap')
    for filename,field in [('pool','pool_fingerprint'),('rmbench','rmbench_fingerprint'),('rb2','rb2_fingerprint')]:
        if fingerprint(read_rows(root/f'{filename}.jsonl'))!=manifest[field]:
            raise ValueError(f'Frozen data changed: {filename}')
    cfg=manifest['models'][key]
    if cfg.get('resume_calibration'):
        stats=Path(cfg['resume_calibration'])/'statistics.npz'
        if hashlib.sha256(stats.read_bytes()).hexdigest()!=manifest['resume_statistics_sha256']:
            raise ValueError('Recovered calibration statistics changed')
    out=root/key;out.mkdir(exist_ok=True)
    args=SimpleNamespace(**cfg,revision='main',device='cuda',dtype='bfloat16',attention='sdpa',
        max_length=2048,truncate=True,add_special_tokens=True,data=str(root/'pool.jsonl'),
        validation_size=500,seed=0,split_unit='prompt',exclude_prompts=root/'exclude.jsonl',
        trials=manifest['trials'],overlap_policy='error',limit=0,paper_reproduction=False)
    starts=time.time();dump(out/'status.json',{'stage':'loading','started_unix':starts})
    model,tokenizer=load_model(args)
    # A small no-intervention check against archived scoring prevents expensive tuning with wrong formatting/head.
    historical=root/f'{key}_historical_base.jsonl'
    rmb=read_rows(root/'rmbench.jsonl')
    if historical.exists():
        ref={r['id']:r for r in read_rows(historical)}
        deltas=[]
        for row in [r for r in rmb if r['id'] in ref][:12]:
            for role in ('chosen','rejected'):
                for i,response in enumerate(row[role]):
                    deltas.append(abs(score(model,tokenizer,row['prompt'],response,args)-ref[row['id']]['score_'+role][i]))
        check={'n_scores':len(deltas),'max_abs_delta':max(deltas),'mean_abs_delta':float(np.mean(deltas))}
        dump(out/'base_smoke.json',check)
        if check['max_abs_delta']>0.15:
            raise ValueError(f'Base score mismatch: {check}')
    if manifest.get('require_pooling_audit'):
        from .pooling_audit import audit
        dump(out/'pooling_audit.json',audit(model,tokenizer,rmb,args))
    args.artifact=out/'calibration'
    if not (args.artifact/'artifact.json').exists():
        args.artifact.mkdir(exist_ok=False)
        dump(out/'status.json',{'stage':'calibration_and_TPE','started_unix':starts})
        fit(args,args.artifact,model,tokenizer)
    artifact=json.loads((args.artifact/'artifact.json').read_text())
    if artifact['validation_fingerprint']!=manifest['calibration_fingerprint']:
        raise ValueError('Calibration differs from frozen common manifest')
    if artifact['selection']!='validation_TPE' or len(json.loads((args.artifact/'trials.json').read_text()))!=manifest['trials']:
        raise ValueError('Expected complete 100-trial calibration')
    for bench in ('rmbench','rb2'):
        args.benchmark=bench;args.data=str(root/f'{bench}.jsonl')
        target=out/bench
        if not (target/'report.json').exists():
            target.mkdir(exist_ok=False)
            dump(out/'status.json',{'stage':bench,'started_unix':starts})
            evaluate(args,target,model,tokenizer)
    split=json.loads((root/'split.json').read_text())
    comparison=compare({m:out/'rmbench'/f'{m}.raw.jsonl' for m in ('base','cirm')},split['val_ids'],split['test_ids'])
    dump(out/'comparison.json',comparison)
    dump(out/'status.json',{'stage':'complete','started_unix':starts,'elapsed_seconds':time.time()-starts})


def collect(root):
    manifest=json.loads((root/'manifest.json').read_text())
    original=json.loads((root/'existing_table.json').read_text())
    added=[];status={};lines=['# CIRM six-model comparison','',
        'Common calibration seed 0, 500 pairs; model-specific 100-trial TPE. RM-Bench test80; RB2 subset macro.','',
        '| Model | Easy | Hard | Avg | RB2 | Status |','|---|---:|---:|---:|---:|---|']
    for key,display in zip(KEYS,DISPLAYS):
        out=root/key
        status[key]=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {'stage':'pending'}
        if status[key]['stage']!='complete':
            lines.append(f'| {display} | — | — | — | — | {status[key]["stage"]} |');continue
        comp=json.loads((out/'comparison.json').read_text());rmb=comp['methods']['cirm']['test80']
        rb2=json.loads((out/'rb2/report.json').read_text())['results']['cirm']
        artifact=json.loads((out/'calibration/artifact.json').read_text())
        if artifact['validation_fingerprint']!=manifest['calibration_fingerprint']:
            raise ValueError('Mismatched calibration in collection')
        metrics={s.title():v for s,v in rmb.items()}
        cells={r['id']:(r['domain'],prompt_cells(r['score_chosen'],r['score_rejected'])) for r in read_rows(out/'rmbench/cirm.raw.jsonl')}
        ids=json.loads((root/'split.json').read_text())['test_ids']
        domains={}
        for label,domain in [('Chat','chat'),('Code','code'),('Math','math'),('Safety-Refuse','safety-refuse'),('Safety-Response','safety-response')]:
            domains[label]={s.title():v for s,v in macro_on(cells,[i for i in ids if cells[i][0]==domain]).items()}
        row={'Model':display,'Method':'CIRM','Configuration':'100-trial RewardBench calibration TPE; seed 0; common clean 500 pairs',
             'CIRM calibration':{'ks':artifact['ks'],'neurons_selected':artifact['neurons_selected'],'artifact':str(out/'calibration')},
             'RM-Bench — held-out 80%':dict(domains,Overall=metrics),
             'RewardBench 2 — canonical subset macro':dict(rb2['subsets'],Overall=rb2['overall']),
             'Source':str(out)}
        added.append(row)
        lines.append(f'| {display} | {100*metrics["Easy"]:.2f} | {100*metrics["Hard"]:.2f} | {100*metrics["Avg"]:.2f} | {100*rb2["overall"]:.2f} | complete |')
    original['rows']=[r for r in original['rows'] if r['Method']!='CIRM']+added
    original['cirm_run']={'manifest':str(root/'manifest.json'),'complete_models':len(added),'required_models':6}
    dump(root/'debias_table_with_cirm.json',original)
    dump(root/'suite_status.json',status)
    (root/'CIRM_TABLE.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','run','collect']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--key',choices=KEYS)
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.root)
    elif a.stage=='collect':collect(a.root)
    elif a.key:
        try:
            run(a.root,a.key)
        except Exception as exc:
            out=a.root/a.key;out.mkdir(exist_ok=True)
            dump(out/'status.json',{'stage':'failed','error':str(exc),'time_unix':time.time()})
            raise
    else:p.error('run requires --key')


if __name__=='__main__':main()
