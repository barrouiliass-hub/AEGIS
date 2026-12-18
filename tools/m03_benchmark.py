"""Freeze validation selections, then evaluate final policies on reserved terrains."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from aegis.reinforcement.mission import FINAL_TERRAINS, TRAINING_SEEDS, VALIDATION_TERRAINS, TRAIN_TERRAINS, MissionEnv
from tools.m03_train import choose, dump, load_model


def final_runs(root):
    runs = {}
    for kind in ('standard','predictive'):
        for seed in TRAINING_SEEDS:
            directory = root / 'final' / f'{kind}-{seed}'
            metadata = json.loads((directory/'training.json').read_text())
            selection = json.loads((directory/'selection.json').read_text())
            if selection['score'] != metadata['best_score']:
                raise ValueError(f'Validation selection and training record differ in {directory}')
            runs[kind,seed] = (directory, metadata, selection)
    return runs


def freeze(root, runs, deployment):
    deployment.mkdir(parents=True, exist_ok=True)
    frozen = {}
    for kind in ('standard','predictive'):
        chosen = max((entry for key,entry in runs.items() if key[0] == kind), key=lambda entry: entry[2]['score'])
        directory, metadata, selection = chosen
        source = directory/'best.zip'
        if hashlib.sha256(source.read_bytes()).hexdigest() != metadata['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed since training in {directory}')
        target = f'{kind}-{metadata["seed"]}.zip'
        shutil.copyfile(source, deployment/target)
        frozen[f'{kind}_v3'] = dict(**metadata, selected_decisions=selection['decisions'], checkpoint=target,
                                     selection='Highest mean validation forest preservation, then stable seed order')
    dump(deployment/'deployment.json', frozen)
    dump(root/'frozen_selection.json', {'deployment': frozen, 'test_terrains': FINAL_TERRAINS,
                                       'all_selected': {p.name: s['decisions'] for p,_,s in runs.values()}})


def paired_summary(standard, predictive, seed=938):
    """Crossed bootstrap: resample scenario columns and paired training-seed rows."""
    baseline, forecast = np.asarray(standard), np.asarray(predictive)
    if baseline.shape != forecast.shape or baseline.ndim != 2 or not baseline.size:
        raise ValueError('Expected matching seed by terrain matrices')
    delta = forecast - baseline
    rng = np.random.default_rng(seed)
    intervals = []
    for _ in range(6000):
        rows = rng.integers(delta.shape[0], size=delta.shape[0])
        cols = rng.integers(delta.shape[1], size=delta.shape[1])
        intervals.append(delta[np.ix_(rows,cols)].mean())
    by_terrain = delta.mean(axis=0)
    sd = float(by_terrain.std(ddof=1)) if by_terrain.size > 1 else 0.
    return {'mean': float(delta.mean()), 'median_scenario_difference': float(np.median(by_terrain)),
            'scenario_sd': sd, 'paired_standardized_effect': float(delta.mean()/sd) if sd else None,
            'interval_95': np.quantile(intervals,[.025,.975]).tolist(),
            'seed_means': delta.mean(axis=1).tolist(), 'terrains': int(delta.shape[1]),
            'paired_training_seeds': int(delta.shape[0]), 'bootstrap_replicates': len(intervals)}


def run_episodes(kind, seeds, model=None, algorithm=None, training_seed=None):
    env = MissionEnv(kind=='predictive', strategy=kind if kind in ('none','traditional') else 'learned',
                     make_observation=model is not None)
    result = []
    for terrain in seeds:
        rng = np.random.default_rng(terrain+9021)
        before = time.perf_counter()
        obs, _ = env.reset(seed=terrain, options={'terrain_seed':terrain})
        preparation = time.perf_counter()-before
        inference = []
        for _ in range(301):
            before = time.perf_counter()
            if model is not None:
                action = choose(algorithm, model, obs, env)
            elif kind == 'random_feasible':
                action = int(rng.choice(np.flatnonzero(env.action_masks())))
            elif kind == 'random_all':
                action = int(rng.integers(env.action_space.n))
            else:
                action = 33
            inference.append((time.perf_counter()-before)*1000)
            before = time.perf_counter()
            obs, _, finished, timeout, info = env.step(action)
            preparation += time.perf_counter()-before
            if finished or timeout:
                break
        result.append(dict(strategy=kind, terrain_seed=terrain, training_seed=training_seed,
                           inference_median_ms=float(np.median(inference)), episode_transition_seconds=preparation, **info))
    return result


def summarize(rows):
    metrics = ('preservation','damage','fuel_loss','active_ticks','tick','water','suppression','wetting','travel',
               'assignments','invalid','reassignments','return_total','inference_median_ms','useful_intervention')
    result = {}
    for kind in dict.fromkeys(row['strategy'] for row in rows):
        group = [row for row in rows if row['strategy']==kind]
        terrain_groups = {terrain:[r for r in group if r['terrain_seed']==terrain]
                          for terrain in sorted({r['terrain_seed'] for r in group})}
        result[kind] = {'episodes': len(group), 'terrains': len(terrain_groups),
                        'training_seeds': sorted({r['training_seed'] for r in group if r['training_seed'] is not None}),
                        'outcomes': {o:sum(r['outcome']==o for r in group) for o in sorted({r['outcome'] for r in group})},
                        'actions': np.sum([r['action_counts'] for r in group], axis=0).tolist()}
        for metric in metrics:
            values = np.array([np.mean([r[metric] for r in stratum]) for stratum in terrain_groups.values()])
            result[kind][metric] = dict(mean=float(values.mean()), median=float(np.median(values)),
                                        terrain_sd=float(values.std(ddof=1)) if len(values)>1 else 0.)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiments/m03'))
    parser.add_argument('--deployment', type=Path, default=Path('models/m03'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.root
    if (root/'final_benchmark.json').exists():
        raise FileExistsError('Preserve the existing final benchmark. Choose a new experiment directory.')
    runs = final_runs(root)
    freeze(root, runs, args.deployment)
    rows = []
    for kind in ('none','traditional','random_all','random_feasible'):
        rows.extend(run_episodes(kind, FINAL_TERRAINS))
        print('Evaluated',kind,flush=True)
    for (kind,seed),(directory,metadata,selection) in runs.items():
        model = load_model(metadata['algorithm'], directory/'best.zip')
        rows.extend(run_episodes(kind, FINAL_TERRAINS, model, metadata['algorithm'], seed))
        print('Evaluated',kind,seed,flush=True)
    means = summarize(rows)
    arrays = {}
    for kind in ('standard','predictive'):
        index = {(r['training_seed'],r['terrain_seed']):r['preservation'] for r in rows if r['strategy']==kind}
        arrays[kind] = [[index[seed,terrain] for terrain in FINAL_TERRAINS] for seed in TRAINING_SEEDS]
    paired = paired_summary(arrays['standard'], arrays['predictive'])
    baseline_by_terrain = {r['terrain_seed']:r['preservation'] for r in rows if r['strategy']=='traditional'}
    traditional = [[baseline_by_terrain[terrain] for terrain in FINAL_TERRAINS]]*len(TRAINING_SEEDS)
    result = dict(summary=means, paired_predictive_minus_standard=paired,
                  paired_standard_minus_traditional=paired_summary(traditional,arrays['standard']),
                  paired_predictive_minus_traditional=paired_summary(traditional,arrays['predictive']),
                  episodes=rows, training_terrains=list(TRAIN_TERRAINS), validation_terrains=list(VALIDATION_TERRAINS),
                  final_terrains=list(FINAL_TERRAINS), training_seeds=list(TRAINING_SEEDS),
                  protocol='Identical 300-tick limits, terrain/ignition RNG, water and capabilities. Fixed full-grid fire draws, weather at 40 and ignition at 80. Bootstrap resamples paired seed rows and terrain columns.')
    dump(root/'final_benchmark.json',result)


if __name__ == '__main__':
    main()
