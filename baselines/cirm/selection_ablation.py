"""Frozen-statistics CIRM k selection: old-candidate reselection and new val TPE."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from baselines.cirm.__main__ import dump, fingerprint, load_model, score_rows, versions
from baselines.cirm.core import FEATURES, select_neurons
from common.selection_protocol import load_split, macro_on, prompt_cells

CHOICES = [50, 100, 200, 500, 1000, 2000, 5000]

def read(path):
    return json.loads(Path(path).read_text())

def rows_at(path):
    with Path(path).open() as f:
        return [json.loads(s) for s in f if s.strip()]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def tolerance(metrics, baseline):
    for pp in range(1, 11):
        if all(metrics[k] >= baseline[k] - pp / 100 for k in ('easy', 'normal')):
            return pp
    return None

def objective(metrics, baseline):
    # Strict ordering: smallest feasible tolerance first, then largest Hard.
    return -2 * (tolerance(metrics, baseline) or 11) + metrics['hard']

def choose(trials, baseline):
    valid = [t for t in trials if tolerance(t['val'], baseline) is not None]
    if not valid:
        return None
    return max(valid, key=lambda t: objective(t['val'], baseline))

def cells(raw):
    return {r['id']: (r['domain'], prompt_cells(r['score_chosen'], r['score_rejected'])) for r in raw}

def raw_scores(rows, scores, method):
    raw, offset = [], 0
    for i, row in enumerate(rows):
        nc = len(row['chosen']) if isinstance(row['chosen'], list) else 1
        nr = len(row['rejected']) if isinstance(row['rejected'], list) else 1
        r = dict(id=row.get('id', i), domain=row.get('domain', row.get('subset', 'unknown')),
                 method=method, score_chosen=scores[offset:offset+nc].tolist(),
                 score_rejected=scores[offset+nc:offset+nc+nr].tolist())
        if 'num_correct' in row:
            r.update(subset=row['subset'], num_correct=int(row['num_correct']),
                     scores=scores[offset:offset+nc+nr].tolist())
        raw.append(r)
        offset += nc + nr
    assert offset == len(scores)
    return raw

def replay(trials, baseline):
    import optuna
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=0))
    for number, saved in enumerate(trials):
        trial = study.ask()
        ks = {f: trial.suggest_categorical(f, CHOICES) for f in FEATURES}
        if saved['number'] != number or ks != saved['ks']:
            raise ValueError('TPE replay changed; cannot resume')
        study.tell(trial, objective(saved['val'], baseline))
    return study

def run(source, key, out):
    out.mkdir(parents=True, exist_ok=True)
    cal = source / key / 'calibration'
    artifact = read(cal / 'artifact.json')
    old_trials = read(cal / 'trials.json')
    assert len(old_trials) == 100
    rows, rb2 = rows_at(source / 'rmbench.jsonl'), rows_at(source / 'rb2.jsonl')
    manifest = read(source / 'manifest.json')
    assert fingerprint(rows) == manifest['rmbench_fingerprint']
    assert fingerprint(rb2) == manifest['rb2_fingerprint']
    val_ids, test_ids = load_split()
    assert not set(val_ids) & set(test_ids)
    by_id = {r.get('id', i): dict(r, id=r.get('id', i)) for i, r in enumerate(rows)}
    assert len(by_id) == len(rows) and set(by_id) == set(val_ids + test_ids)
    val_rows = [by_id[i] for i in val_ids]
    base_raw = rows_at(source / key / 'rmbench/base.raw.jsonl')
    assert set(cells(base_raw)) == set(by_id)
    base_val = macro_on(cells(base_raw), val_ids)
    stats_path = cal / 'statistics.npz'
    config = dict(schema=1, source=str(source.resolve()), key=key,
                  artifact_sha256=sha(cal / 'artifact.json'), statistics_sha256=sha(stats_path),
                  trials_sha256=sha(cal / 'trials.json'), base_sha256=sha(source / key / 'rmbench/base.raw.jsonl'),
                  rmbench_fingerprint=fingerprint(rows), rb2_fingerprint=fingerprint(rb2),
                  val_ids=val_ids, test_ids=test_ids, base_val=base_val,
                  seed=0, trials=100, choices=CHOICES, max_tolerance_pp=10,
                  objective='-2 * required_tolerance_pp + Hard; infeasible uses 11',
                  aggregation='repository_five_domain_macro', versions=versions(),
                  arms=['old_100_reselected', 'new_100_tpe'],
                  statistics='unchanged RewardBench500 correlations and medians')
    if (out / 'manifest.json').exists():
        assert read(out / 'manifest.json') == config, 'Experiment inputs changed'
    else:
        dump(out / 'manifest.json', config)
    args = SimpleNamespace(**{k: artifact[k] for k in ('model', 'preset', 'dtype', 'max_length', 'add_special_tokens', 'attention', 'truncate')},
                           revision=artifact['resolved_revision'] or artifact['revision'], device='cuda')
    model, tokenizer = load_model(args)
    assert getattr(model.config, '_commit_hash', None) == artifact['resolved_revision']
    assert getattr(model, '_cirm_adapter_sha256', None) == artifact.get('adapter_sha256')
    medians, rho = (np.load(stats_path)[k] for k in ('medians', 'rho'))
    token_position = artifact.get('token_position', 'attention_last')
    # Validate unchanged baseline inference against the saved run before searching.
    smoke_rows = val_rows[:4]
    smoke = score_rows(model, tokenizer, smoke_rows, args, artifact['layout'])
    base_by_id = {r['id']: r for r in base_raw}
    reference = np.asarray([s for r in smoke_rows for role in ('score_chosen', 'score_rejected') for s in base_by_id[r['id']][role]])
    max_diff = float(np.max(np.abs(smoke - reference)))
    dump(out / 'baseline_smoke.json', dict(max_abs_diff=max_diff, n=len(smoke), threshold=0.15))
    assert max_diff <= 0.15, 'Baseline inference changed'
    cache = out / 'val_cache'
    cache.mkdir(exist_ok=True)
    def evaluate_k(ks):
        path = cache / ('_'.join(str(ks[f]) for f in FEATURES) + '.json')
        if path.exists():
            result = read(path)
            assert result['ks'] == ks
            return result
        ids, _ = select_neurons(rho, ks)
        scores = score_rows(model, tokenizer, val_rows, args, artifact['layout'], ids, medians, token_position=token_position)
        raw = raw_scores(val_rows, scores, 'candidate')
        result = dict(ks=ks, neurons_selected=len(ids), val=macro_on(cells(raw), val_ids), raw=raw)
        dump(path, result)
        return result
    for arm in config['arms']:
        arm_dir = out / arm
        arm_dir.mkdir(exist_ok=True)
        trial_path = arm_dir / 'trials.json'
        trials = read(trial_path) if trial_path.exists() else []
        study = replay(trials, base_val) if arm == 'new_100_tpe' else None
        for number in range(len(trials), 100):
            if study is None:
                ks = old_trials[number]['ks']
            else:
                trial = study.ask()
                ks = {f: trial.suggest_categorical(f, CHOICES) for f in FEATURES}
            result = evaluate_k(ks)
            record = {k: result[k] for k in ('ks', 'neurons_selected', 'val')}
            record.update(number=number, tolerance_pp=tolerance(result['val'], base_val), objective=objective(result['val'], base_val))
            if study is not None:
                study.tell(trial, record['objective'])
            trials.append(record)
            dump(trial_path, trials)
            print(f'{key} {arm} trial={number} {record}', flush=True)
        winner = choose(trials, base_val)
        selection = dict(arm=arm, selected=winner, rule='minimal tolerance in 1..10 pp, then max val Hard, first tie',
                         unique_k=len({tuple(t['ks'][f] for f in FEATURES) for t in trials}),
                         val_sensitivity={m: dict(min=float(np.min([t['val'][m] for t in trials])),
                                                 median=float(np.median([t['val'][m] for t in trials])),
                                                 max=float(np.max([t['val'][m] for t in trials]))) for m in ('easy', 'normal', 'hard', 'avg')})
        # Commit both selections before accessing test outcomes from either arm.
        dump(arm_dir / 'selection.json', selection)
    for arm in config['arms']:
        arm_dir = out / arm
        selection = read(arm_dir / 'selection.json')
        if selection['selected'] is None:
            dump(arm_dir / 'report.json', dict(status='no_candidate_within_10pp', selection=selection))
            continue
        if (arm_dir / 'report.json').exists():
            continue
        ids, _ = select_neurons(rho, selection['selected']['ks'])
        report = dict(selection=selection, base_val=base_val)
        for benchmark, data in [('rmbench', rows), ('rb2', rb2)]:
            path = arm_dir / (benchmark + '.raw.json')
            if path.exists():
                raw = read(path)
            else:
                scores = score_rows(model, tokenizer, data, args, artifact['layout'], ids, medians, token_position=token_position)
                raw = raw_scores(data, scores, arm)
                dump(path, raw)
            if benchmark == 'rmbench':
                report['val'] = macro_on(cells(raw), val_ids)
                assert report['val'] == selection['selected']['val'], 'Repeated validation inference changed'
                report['test'] = macro_on(cells(raw), test_ids)
                report['baseline_test'] = macro_on(cells(base_raw), test_ids)
                old_raw = rows_at(source / key / 'rmbench/cirm.raw.jsonl')
                report['original_cirm_test'] = macro_on(cells(old_raw), test_ids)
            else:
                from common.rb2_metrics import per_subset_accuracy_by_group
                values = per_subset_accuracy_by_group(raw, lambda r: r['method'])[arm]
                report['rb2'] = dict(subsets=values, overall=float(np.mean(list(values.values()))))
        dump(arm_dir / 'report.json', report)
    dump(out / 'status.json', dict(status='complete'))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--key', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    run(a.source, a.key, a.out)
