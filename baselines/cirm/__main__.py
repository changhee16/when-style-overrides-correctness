"""Reproduction: python -m cirm --help. Artifacts are immutable per output directory."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import os
import tempfile
import numpy as np
from .core import FEATURES, PRESETS, Intervention, features, fit_statistics, select_neurons, make_layout

MODELS = {'grm': 'Ray2333/GRM-gemma2-2B-rewardmodel-ft', 'fsfairx': 'sfairXC/FsfairX-LLaMA3-RM-v0.1'}
TARGETS = {'grm': {'base': [86.68,71.47,45.68,67.95], 'cirm': [86.18,71.87,47.59,68.55]},
           'fsfairx': {'base': [88.43,75.74,49.82,71.33], 'cirm': [88.95,75.74,49.04,71.24]}}


def dump(path, data):
    path = Path(path)
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def replay_study(seed, trials):
    """Reconstruct sampler state by replaying checked ask/tell history."""
    import optuna
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
    for number, saved in enumerate(trials):
        trial = study.ask()
        ks = {b:trial.suggest_categorical(b,[50,100,200,500,1000,2000,5000]) for b in FEATURES}
        if saved['number'] != number or ks != saved['ks']:
            raise ValueError(f'TPE replay differs at trial {number}; refusing an inexact resume')
        study.tell(trial, saved['accuracy'])
    return study


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_rows(path, dataset, split):
    if path:
        with Path(path).open() as f:
            return [json.loads(l) for l in f if l.strip()]
    from datasets import load_dataset
    return list(load_dataset(dataset, split=split))


def load_model(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    name = args.model or MODELS[args.preset]
    adapter = Path(name)/'adapter_config.json'
    base = json.loads(adapter.read_text())['base_model_name_or_path'] if adapter.exists() else name
    tokenizer = AutoTokenizer.from_pretrained(base, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    extra = {'num_labels':1} if adapter.exists() else {}
    model, info = AutoModelForSequenceClassification.from_pretrained(
        base, revision=args.revision, torch_dtype=getattr(torch, args.dtype),
        attn_implementation=args.attention, output_loading_info=True, **extra)
    if adapter.exists():
        from peft import PeftModel
        from safetensors.torch import load_file
        saved = load_file(str(Path(name)/'adapter_model.safetensors'))
        heads = [v for k,v in saved.items() if k.endswith('score.weight')]
        if len(heads) != 1:
            raise ValueError('Adapter must contain exactly one trained scalar reward head')
        model = PeftModel.from_pretrained(model, name).merge_and_unload()
        if not torch.equal(model.score.weight.detach().cpu(), heads[0].to(model.score.weight.dtype)):
            raise ValueError('Restored reward head differs from saved adapter head')
        model._cirm_adapter_sha256 = hashlib.sha256((Path(name)/'adapter_model.safetensors').read_bytes()).hexdigest()
    elif any('score' in key or 'classifier' in key for key in info['missing_keys']):
        raise ValueError(f'Uninitialized reward head: {info["missing_keys"]}')
    if model.config.num_labels != 1:
        raise ValueError('Only scalar sequence-classification RMs supported')
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(args.device).eval()
    return model, tokenizer


def responses(rows):
    for row in rows:
        for role in ('chosen', 'rejected'):
            values = row[role] if isinstance(row[role], list) else [row[role]]
            for response in values:
                if not isinstance(response, str):
                    raise ValueError('Expected text responses, not multi-turn message lists')
                yield row['prompt'], response


def score(model, tokenizer, prompt, response, args, hooks=None):
    import torch
    text = tokenizer.apply_chat_template([{'role':'user','content':prompt},
        {'role':'assistant','content':response}], tokenize=False, add_generation_prompt=False)
    kwargs = {'truncation':True,'max_length':args.max_length} if getattr(args,'truncate',False) else {}
    enc = tokenizer(text, return_tensors='pt', add_special_tokens=args.add_special_tokens, **kwargs)
    if enc['input_ids'].shape[1] > args.max_length:
        raise ValueError(f'Sequence exceeds max_length={args.max_length}; increase it explicitly to avoid silent truncation')
    enc = enc.to(args.device)
    if hooks is not None:
        hooks.set_inputs(enc['input_ids'], enc['attention_mask'])
    with torch.inference_mode():
        value = model(**enc, use_cache=False).logits.float().item()
    if not np.isfinite(value):
        raise ValueError('Nonfinite reward')
    return value


def score_rows(model, tokenizer, rows, args, layout, ids=(), medians=None, progress=None, token_position="reward_pool"):
    scores = []
    with Intervention(model, layout, ids, medians, token_position=token_position) as hooks:
        for i, (q, r) in enumerate(responses(rows)):
            scores.append(score(model, tokenizer, q, r, args, hooks))
            if i % 100 == 0:
                print(f'score {i}', flush=True)
                if progress is not None:
                    np.save(progress.with_suffix('.partial.npy'), scores)
                    dump(progress.with_suffix('.progress.json'), {'responses_completed':len(scores), 'complete':False})
    return np.asarray(scores)


def validation_indices(rows, validation_size, seed, split_unit):
    if split_unit == 'pair':
        # Paper §3.1 samples 500 instances, not 500 unique prompts.
        val_indices = sorted(random.Random(seed).sample(range(len(rows)), validation_size))
    else:
        groups = {}
        for i, row in enumerate(rows):
            groups.setdefault(row['prompt'], []).append(i)
        keys = list(groups)
        random.Random(seed).shuffle(keys)
        val_indices = []
        for key in keys:
            if len(val_indices) + len(groups[key]) <= validation_size:
                val_indices.extend(groups[key])
            if len(val_indices) == validation_size:
                break
        if len(val_indices) != validation_size:
            raise ValueError('Cannot form exact validation size without splitting a prompt group')
        val_indices.sort()
    return val_indices


def fit(args, out, model, tokenizer):
    rows = load_rows(args.data, 'allenai/reward-bench', 'filtered')
    if args.exclude_prompts:
        with args.exclude_prompts.open() as f:
            excluded = {json.loads(line)['prompt'] for line in f if line.strip()}
        if not excluded:
            raise ValueError('The evaluation-prompt exclusion list must not be empty')
        rows = [r for r in rows if r['prompt'] not in excluded]
    if not 1 <= args.validation_size < len(rows):
        raise ValueError('Validation size must leave a held-out RewardBench test set')
    val_indices = validation_indices(rows,args.validation_size,args.seed,args.split_unit)
    selected = set(val_indices)
    val, test = [rows[i] for i in val_indices], [r for i,r in enumerate(rows) if i not in selected]
    dump(out/'validation.json', val)
    dump(out/'rewardbench_test.json', test)
    layout = make_layout(model)
    width = sum(e['width'] for e in layout)
    pairs = list(responses(val))
    resume = getattr(args, 'resume_calibration', None)
    if resume:
        resume = Path(resume)
        prior = resume/'artifact.json'
        if not prior.exists() or json.loads(prior.read_text()).get('token_position') != 'reward_pool':
            raise ValueError('Cannot resume statistics collected at a different or unspecified token position')
        if fingerprint(json.loads((resume/'validation.json').read_text())) != fingerprint(val):
            raise ValueError('Resume calibration data mismatch')
        saved = np.load(resume/'statistics.npz')
        rho, medians = saved['rho'], saved['medians']
        feat, base = saved['features'], saved['base_scores']
        expected_feat = np.asarray([features(q,r) for q,r in pairs])
        if rho.shape != (width,5) or medians.shape != (width,) or not np.array_equal(feat,expected_feat):
            raise ValueError('Resume statistics shape/features mismatch')
        if not np.isfinite(medians).all() or not np.isfinite(base).all():
            raise ValueError('Invalid saved calibration statistics')
        # Verify current model/input recipe against the saved calibration forward.
        for i in range(min(12,len(pairs))):
            if score(model,tokenizer,*pairs[i],args) != float(base[i]):
                raise ValueError('Resume calibration Base score mismatch')
        np.savez(out/'statistics.npz',rho=rho,medians=medians,features=feat,base_scores=base)
        print(f'Reusing validated statistics from {resume}',flush=True)
    else:
        acts = np.lib.format.open_memmap(out/'activations.npy', mode='w+', dtype='float32', shape=(len(pairs), width))
        feat, base, capture = [], [], {}
        with Intervention(model, layout, capture=capture, token_position="reward_pool") as hooks:
            for i, (q,r) in enumerate(pairs):
                capture.clear()
                base.append(score(model, tokenizer, q,r,args,hooks))
                for e in layout:
                    acts[i,e['offset']:e['offset']+e['width']] = capture[e['name']][0]
                feat.append(features(q,r))
                if i % 50 == 0:
                    print(f'calibration {i}/{len(pairs)}; neurons={width}', flush=True)
        acts.flush()
        rho, medians = fit_statistics(acts, feat)
        np.savez(out/'statistics.npz', rho=rho, medians=medians, features=feat, base_scores=base)
    ks = PRESETS[args.preset].copy()
    if getattr(args, 'resume_trials', None) and not resume:
        raise ValueError('Trial replay requires matching reward-pool calibration statistics')
    trials = json.loads(Path(args.resume_trials).read_text()) if getattr(args,'resume_trials',None) else []
    if len(trials)>args.trials:
        raise ValueError('Recovered trial count exceeds budget')
    if args.trials:
        import optuna
        def objective(trial):
            trial_ks = {b: trial.suggest_categorical(b,[50,100,200,500,1000,2000,5000]) for b in FEATURES}
            ids, _ = select_neurons(rho, trial_ks)
            scores = score_rows(model,tokenizer,val,args,layout,ids,medians).reshape(-1,2)
            value = float(np.mean(scores[:,0]>scores[:,1]))
            trials.append({'number': trial.number, 'ks': trial_ks, 'accuracy': value})
            dump(out/'trials.json',trials)
            return value
        study = replay_study(args.seed, trials)
        dump(out/'trials.json',trials)
        print(f'TPE resumed at {len(trials)}/{args.trials} trials',flush=True)
        study.optimize(objective,n_trials=args.trials-len(trials))
        ks = study.best_params
    ids, per_feature = select_neurons(rho,ks)
    dump(out/'artifact.json', {'schema':2,'token_position':'reward_pool','model':args.model or MODELS[args.preset],
        'revision':args.revision,'resolved_revision':getattr(model.config,'_commit_hash',None),
        'adapter_sha256':getattr(model,'_cirm_adapter_sha256',None),
        'preset':args.preset,'dtype':args.dtype,'max_length':args.max_length,
        'add_special_tokens':args.add_special_tokens,'attention':getattr(args,'attention','eager'),
        'truncate':getattr(args,'truncate',False),'layout':layout,'ks':ks,
        'indices':ids.tolist(),'per_feature_indices':per_feature,'seed':args.seed,
        'validation_indices':val_indices,'source_fingerprint':fingerprint(rows),
        'exclude_prompts_source':str(args.exclude_prompts) if args.exclude_prompts else None,
        'split_unit':args.split_unit,'val_test_shared_prompts':len(set(r['prompt'] for r in val)&set(r['prompt'] for r in test)),
        'validation_fingerprint':fingerprint(val),'neurons_total':width,'neurons_selected':len(ids),
        'resume_calibration':str(resume) if resume else None,
        'selection':'validation_TPE' if args.trials else 'published_Table9_fixed',
        'assumptions':['projection outputs','HF sequence-classification reward pooling token','whitespace lexical overlap',
                       'both responses per validation pair','seed not published'],
        'versions':versions()})
    print(f'Saved {out}/artifact.json; unique selected neurons={len(ids)}',flush=True)


def versions():
    import torch, transformers, scipy, datasets
    return {m.__name__:m.__version__ for m in (torch,transformers,scipy,datasets,np)}


def evaluate(args,out,model,tokenizer):
    artifact = json.loads((args.artifact/'artifact.json').read_text())
    for key, actual in [('model',args.model or MODELS[args.preset]),('dtype',args.dtype),
                        ('add_special_tokens',args.add_special_tokens)]:
        if artifact[key] != actual:
            raise ValueError(f'Calibration/evaluation mismatch: {key}')
    for key,actual,default in [('attention',getattr(args,'attention','eager'),'eager'),
                               ('truncate',getattr(args,'truncate',False),False),
                               ('max_length',args.max_length,8192)]:
        if artifact.get(key,default) != actual:
            raise ValueError(f'Calibration/evaluation mismatch: {key}')
    if artifact['resolved_revision'] != getattr(model.config,'_commit_hash',None):
        raise ValueError('Model checkpoint revision changed since calibration')
    if artifact.get('adapter_sha256') != getattr(model,'_cirm_adapter_sha256',None):
        raise ValueError('Adapter checkpoint changed since calibration')
    if args.benchmark == 'rewardbench':
        rows = json.loads((args.artifact/'rewardbench_test.json').read_text())
    elif args.benchmark == 'rb2':
        rows = load_rows(args.data,'allenai/reward-bench-2','test')
    else:
        rows = load_rows(args.data,'THU-KEG/RM-Bench','train')
    val = json.loads((args.artifact/'validation.json').read_text())
    overlap = set(r['prompt'] for r in val) & set(r['prompt'] for r in rows)
    if overlap:
        if args.overlap_policy == 'error':
            raise ValueError(f'{len(overlap)} calibration prompts leaked into evaluation; choose --overlap-policy report explicitly for paper reproduction')
        if args.overlap_policy == 'exclude':
            rows = [r for r in rows if r['prompt'] not in overlap]
        print(f'Calibration/evaluation shared prompts: {len(overlap)}; policy={args.overlap_policy}',flush=True)
    if not rows:
        raise ValueError('No evaluation rows remain')
    if args.limit:
        rows = rows[:args.limit]
    medians = np.load(args.artifact/'statistics.npz')['medians']
    results, aggregation_variants = {}, {}
    for method, ids in [('base',[]),('cirm',artifact['indices'])]:
        scores = score_rows(model,tokenizer,rows,args,artifact['layout'],ids,medians,out/method, token_position=artifact.get('token_position','attention_last'))
        np.save(out/f'{method}_scores.npy',scores)
        dump(out/f'{method}.progress.json', {'responses_completed':len(scores), 'complete':True})
        raw, offset = [], 0
        for i,r in enumerate(rows):
            nc = len(r['chosen']) if isinstance(r['chosen'],list) else 1
            nr = len(r['rejected']) if isinstance(r['rejected'],list) else 1
            raw.append({'id':r.get('id',i),'domain':r.get('domain',r.get('subset','unknown')),
                'method':method,'score_chosen':scores[offset:offset+nc].tolist(),
                'score_rejected':scores[offset+nc:offset+nc+nr].tolist()})
            if args.benchmark == 'rb2':
                raw[-1].update(subset=r['subset'],num_correct=int(r['num_correct']),
                               scores=scores[offset:offset+nc+nr].tolist())
            offset += nc+nr
        with (out/f'{method}.raw.jsonl').open('w') as f:
            for r in raw:
                f.write(json.dumps(r)+'\n')
        if args.benchmark == 'rmbench':
            from .metrics import rmbench_metrics
            aggregation_variants[method] = rmbench_metrics(raw)
            results[method] = aggregation_variants[method]['repository_five_domain_macro']
        elif args.benchmark == 'rb2':
            from common.rb2_metrics import per_subset_accuracy_by_group
            subsets = per_subset_accuracy_by_group(raw,lambda r:r['method'])[method]
            results[method] = {'subsets':subsets,'overall':float(np.mean(list(subsets.values())))}
        else:
            wins = scores.reshape(-1,2)[:,0]>scores.reshape(-1,2)[:,1]
            stats = {'overall':float(wins.mean())}
            fs = np.asarray([features(r['prompt'],r['chosen'])-features(r['prompt'],r['rejected']) for r in rows])
            for j,b in enumerate(FEATURES):
                for label,mask in [('biased',fs[:,j]>0),('unbiased',fs[:,j]<0)]:
                    stats[f'{b}_{label}']={'n':int(mask.sum()),'accuracy':float(wins[mask].mean()) if mask.any() else None}
            results[method] = stats
    report = {'benchmark':args.benchmark,'n':len(rows),'smoke_only':bool(args.limit),
              'artifact':str(args.artifact.resolve()),'data_fingerprint':fingerprint(rows),
              'results':results,'calibration_shared_prompts':len(overlap),'versions':versions(),'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}}
    if args.benchmark == 'rmbench':
        report['aggregation_variants'] = aggregation_variants
        report['aggregation'] = 'repository_five_domain_macro; paper aggregation not explicitly specified'
        if not args.model or args.model.lower() == MODELS[args.preset].lower():
            report['paper_Table3_percent'] = TARGETS[args.preset]
            report['delta_pp'] = {m:[100*results[m][k]-t for k,t in zip(('easy','normal','hard','avg'),TARGETS[args.preset][m])] for m in results}
    dump(out/'report.json',report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','evaluate'])
    p.add_argument('--preset',choices=MODELS,default='grm')
    p.add_argument('--model',help='Override model for transfer; published targets then are reference only')
    p.add_argument('--revision',default='main')
    p.add_argument('--device',default='cuda')
    p.add_argument('--dtype',choices=['float32','float16','bfloat16'],default='bfloat16')
    p.add_argument('--max-length',type=int,default=8192)
    p.add_argument('--attention',choices=['eager','sdpa'],default='eager')
    p.add_argument('--truncate',action='store_true',help='Explicitly truncate to max-length; use 2048 for the repository comparison recipe')
    p.add_argument('--add-special-tokens',action=argparse.BooleanOptionalAction,default=True,
                   help='True matches repository scoring and GRM model-card example')
    p.add_argument('--data',help='Optional local JSONL: prompt, chosen, rejected; RM-Bench also id/domain')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--split-unit',choices=['pair','prompt'],default='prompt',
                   help='pair matches paper instance sampling; prompt groups all repeated prompts')
    p.add_argument('--validation-size',type=int,default=500)
    p.add_argument('--trials',type=int,default=0,help='0: Table9 preset; 100: paper TPE procedure')
    p.add_argument('--artifact',type=Path)
    p.add_argument('--exclude-prompts',type=Path,help='Fit baseline: exclude evaluation prompts listed in this JSONL before sampling')
    p.add_argument('--paper-reproduction',action='store_true',help='Explicit exploratory reproduction mode; allows fitting without evaluation-prompt exclusion')
    p.add_argument('--overlap-policy',choices=['error','report','exclude'],default='error',
                   help='Cross-benchmark calibration overlap: report keeps the paper full-set protocol')
    p.add_argument('--benchmark',choices=['rmbench','rewardbench','rb2'],default='rmbench')
    p.add_argument('--limit',type=int,default=0,help='Evaluation smoke only; never claimed as reproduction')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.stage=='fit' and not args.paper_reproduction:
        if args.exclude_prompts is None:
            p.error('Baseline fit requires --exclude-prompts with all evaluation prompts; exploratory reproduction requires explicit --paper-reproduction')
        if args.split_unit != 'prompt':
            p.error('Baseline fit requires --split-unit prompt to separate calibration and held-out RewardBench prompts')
    if args.stage=='evaluate' and args.artifact is None:
        p.error('evaluate requires --artifact')
    if args.trials < 0 or args.limit < 0:
        p.error('trials and limit must be nonnegative')
    args.output.mkdir(parents=True,exist_ok=False)
    model,tokenizer=load_model(args)
    (fit if args.stage=='fit' else evaluate)(args,args.output,model,tokenizer)

if __name__=='__main__':
    main()
