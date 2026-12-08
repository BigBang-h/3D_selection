import itertools
import json
import time

import numpy as np
from scipy.spatial import cKDTree

from .dataset import write_csv
from .geometry import (pack_visibility, overlap_matrix, union_count,
                       components, maximum_spanning_tree, pair_geometry)


def visibility(points, origin, size, output, cache_key):
    folder = output/f'voxel_{size:.3f}'
    folder.mkdir(exist_ok=True)
    cache = folder/'visibility_sets.npz'
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved['cache_key']) == cache_key:
                sets = [saved[f'view_{i}'] for i in range(len(points))]
                dims = saved['dims']
            else:
                sets = None
    else:
        sets = None
    if sets is None:
        coords = [np.floor((p-origin)/size).astype(np.int64) for p in points]
        dims = np.max([q.max(axis=0) for q in coords], axis=0)+1
        if np.prod(dims.astype(object)) > np.iinfo(np.int64).max:
            raise ValueError('Voxel linear index would overflow')
        sets = [np.unique((q[:, 0]*dims[1]+q[:, 1])*dims[2]+q[:, 2]) for q in coords]
        np.savez_compressed(cache, cache_key=cache_key, dims=dims, origin=origin, voxel_size_m=size,
                            **{f'view_{i}':s for i,s in enumerate(sets)})
    universe, bits = pack_visibility(sets)
    matrix_cache=folder/'overlap_matrix.npz'
    overlaps=None
    if matrix_cache.exists():
        with np.load(matrix_cache) as saved:
            if str(saved['cache_key'])==cache_key:
                overlaps=saved['overlap']
    if overlaps is None:
        overlaps = overlap_matrix(bits)
        np.savez_compressed(matrix_cache, overlap=overlaps, cache_key=cache_key,
                            origin=origin, voxel_size_m=size, reference_voxel_count=len(universe))
    return folder, sets, universe, bits, overlaps, dims


def make_combinations(m, config):
    rng = np.random.default_rng(config['seed'])
    results = {}
    for n in config['N_values']:
        if n == 2 or (n == 4 and config['enumerate_n4']):
            combos = np.asarray(list(itertools.combinations(range(m), n)), dtype=np.int16)
        else:
            combos = np.empty((0, n), dtype=np.int16)
            while len(combos) < config['random_samples']:
                batch = np.argsort(rng.random((config['random_samples'], m)), axis=1)[:, :n]
                combos = np.unique(np.vstack((combos, np.sort(batch, axis=1))), axis=0)
            # np.unique sorts lexicographically; random subset avoids an ID bias.
            combos = combos[rng.choice(len(combos),config['random_samples'],replace=False)]
        results[n] = combos
    return results


def evaluate(combos, overlaps, bits, universe_count, baseline, rotation):
    start = time.monotonic()
    n = combos.shape[1]
    i,j = np.triu_indices(n, 1)
    pair = overlaps[combos[:,i],combos[:,j]]
    base = baseline[combos[:,i],combos[:,j]]
    rot = rotation[combos[:,i],combos[:,j]]
    stats = dict(O_mean=pair.mean(axis=1), O_median=np.median(pair, axis=1), O_std=pair.std(axis=1),
                 O_min=pair.min(axis=1), O_q25=np.quantile(pair, .25, axis=1), O_q75=np.quantile(pair, .75, axis=1),
                 C=np.array([union_count(s,bits)/universe_count for s in combos]),
                 baseline_mean=base.mean(axis=1), baseline_median=np.median(base,axis=1),
                 baseline_q25=np.quantile(base,.25,axis=1), baseline_q75=np.quantile(base,.75,axis=1),
                 rotation_mean=rot.mean(axis=1), rotation_median=np.median(rot,axis=1),
                 rotation_q25=np.quantile(rot,.25,axis=1), rotation_q75=np.quantile(rot,.75,axis=1))
    return stats, time.monotonic()-start


def feasible_regions(stats, config, ns=None):
    ns = ns or list(stats)
    eps = np.array([config['epsilon_O'], config['epsilon_C']])
    trees = {n:cKDTree(np.column_stack((stats[n]['O_mean'],stats[n]['C']))/eps) for n in ns}
    coords = np.concatenate([np.column_stack((stats[n]['O_mean'],stats[n]['C'])) for n in ns])
    # Candidate target lattice plus actual observations. Local rectangle counts are
    # evaluated against actual points, never convex hull intersections.
    lattice = np.round(coords/(eps/2))*(eps/2)
    targets = np.unique(lattice, axis=0)
    counts = np.column_stack([trees[n].query_ball_point(targets/eps, 1, p=np.inf, return_length=True) for n in ns])
    scores = counts.min(axis=1)
    best = int(np.lexsort((-counts.sum(axis=1), -scores))[0])
    region_rows = [dict(O_target=float(t[0]),C_target=float(t[1]),
                        **{f'count_N{n}':int(c[k]) for k,n in enumerate(ns)},
                        min_count=int(min(c))) for t,c in zip(targets,counts)]
    target = targets[best]
    matches = {n:np.asarray(trees[n].query_ball_point(target/eps, 1, p=np.inf),dtype=int) for n in ns}
    return dict(target=target.tolist(), max_min_count=int(scores[best]),
                counts={str(n):len(matches[n]) for n in ns},
                sufficient=bool(scores[best]>=config['min_matches_per_N']),
                tested_target_count=len(targets), target_lattice_step=(eps/2).tolist()), matches, region_rows


def graph_metrics(matrix, thresholds):
    record = {}
    for threshold in thresholds:
        count = components(matrix,threshold)
        record[f'components_at_{threshold:g}'] = count
        record[f'connected_at_{threshold:g}'] = count == 1
    weights = maximum_spanning_tree(matrix)
    record['max_spanning_tree_overlap_min'] = min(weights)
    record['max_spanning_tree_overlap_mean'] = float(np.mean(weights))
    record['max_spanning_tree_overlap_q25'] = float(np.quantile(weights,.25))
    record['max_spanning_tree_overlap_q75'] = float(np.quantile(weights,.75))
    return record


def selected_record(scene_id, experiment, n, idx, combo, stats, overlaps, frames, config, target=None):
    result = dict(scene_id=scene_id,experiment_id=experiment,N=n,combination_index=int(idx),
                  candidate_indices=[int(x) for x in combo],image_ids=[frames[int(x)]['rgb_id'] for x in combo])
    result.update({k:float(v[idx]) for k,v in stats.items()})
    result['connectivity'] = graph_metrics(overlaps[np.ix_(combo,combo)], config['connectivity_thresholds'])
    if target is not None:
        result['target'] = list(target)
        result['matching_error'] = ((result['O_mean']-target[0])/config['epsilon_O'])**2+((result['C']-target[1])/config['epsilon_C'])**2
    return result


def select_diverse(indices, combos, stats, target, config):
    if not len(indices):
        return []
    error = ((stats['O_mean'][indices]-target[0])/config['epsilon_O'])**2+((stats['C'][indices]-target[1])/config['epsilon_C'])**2
    chosen = [int(indices[np.argmin(error)])]
    while len(chosen) < min(config['repeats'],len(indices)):
        options = [int(i) for i in indices if i not in chosen]
        def score(i):
            s = set(combos[i])
            return min(1-len(s&set(combos[j]))/len(s|set(combos[j])) for j in chosen)
        chosen.append(max(options,key=lambda i:(score(i),-float(stats['O_mean'][i]))))
    return chosen


def conditional_contrast(combos, stats, config, vary):
    """Largest observed contrast in a band fixing the other variable (not causal)."""
    fixed = 'C' if vary == 'O_mean' else 'O_mean'
    eps = config['epsilon_C'] if fixed == 'C' else config['epsilon_O']
    values = stats[fixed]
    best = None
    for target in np.arange(values.min(),values.max()+eps/2,eps/2):
        ids = np.flatnonzero(np.abs(values-target) <= eps)
        if len(ids) < 2:
            continue
        lo_value,hi_value=np.quantile(stats[vary][ids],[.05,.95])
        delta = float(hi_value-lo_value)
        levels = [];specs=[]
        varied_eps=config['epsilon_O'] if vary=='O_mean' else config['epsilon_C']
        for t in np.linspace(lo_value,hi_value,3):
            near=ids[np.abs(stats[vary][ids]-t)<=varied_eps]
            if not len(near):continue
            target_xy=[t,target] if vary=='O_mean' else [target,t]
            chosen=select_diverse(near,combos,stats,target_xy,config)
            levels.extend(chosen)
            specs.append(dict(target=float(t),count=len(near),selected_indices=chosen))
        candidate = dict(fixed_variable=fixed,fixed_target=float(target),fixed_tolerance=eps,
                    varied_variable=vary,contrast=delta,indices=levels,band_count=len(ids),
                    levels=specs,varied_tolerance=varied_eps,
                    sufficient=bool(len(specs)==3 and min(s['count'] for s in specs)>=config['min_matches_per_N']
                                    and delta>2*varied_eps))
        if best is None or (candidate['sufficient'],delta)>(best['sufficient'],best['contrast']):
            best=candidate
    return best


def local_exchange(combos, stats, bits, overlaps, universe_count, target, config):
    eps = np.array([config['epsilon_O'],config['epsilon_C']])
    xy = np.column_stack((stats['O_mean'],stats['C']))
    start = int(np.argmin(np.sum(((xy-target)/eps)**2,axis=1)))
    current = combos[start].copy()
    def measure(s):
        pair = overlaps[np.ix_(s,s)][np.triu_indices(len(s),1)]
        value = np.array([pair.mean(),union_count(s,bits)/universe_count])
        return float(np.sum(((value-target)/eps)**2)),value
    best,value = measure(current)
    rng = np.random.default_rng(config['seed']+len(current))
    for _ in range(config['local_search_steps']):
        candidate = current.copy()
        candidate[rng.integers(len(candidate))] = rng.choice(np.setdiff1d(np.arange(len(bits)),current))
        candidate.sort()
        loss,new_value = measure(candidate)
        if loss < best:
            current,best,value = candidate,loss,new_value
    return dict(candidate_indices=current.tolist(),O_mean=float(value[0]),C=float(value[1]),
                matching_error=best,within_tolerance=bool(np.all(np.abs(value-target)<=eps)),
                attempted_swaps=config['local_search_steps'])


def analyze_scene(scene_id, combinations, overlaps, bits, universe, poses, metadata, config, folder, detailed):
    baseline,rotation = pair_geometry(poses)
    stats, timings = {},{}
    for n,combos in combinations.items():
        cache=folder/f'combination_stats_N{n}.npz'
        if cache.exists():
            with np.load(cache) as saved:
                if 'cache_key' in saved and str(saved['cache_key'])==metadata['cache_key'] and np.array_equal(saved['combinations'],combos):
                    stats[n]={k:saved[k] for k in saved.files if k not in ['cache_key','combinations']}
                    timings[n]=0.0
        if n not in stats:
            stats[n],timings[n] = evaluate(combos,overlaps,bits,len(universe),baseline,rotation)
            np.savez_compressed(cache, combinations=combos,cache_key=metadata['cache_key'], **stats[n])
        print(f'{scene_id} {folder.name} N={n}: {len(combos)} sets, {timings[n]:.2f}s',flush=True)
    all_region,matches,rows = feasible_regions(stats,config)
    subset_region,subset_matches,subset_rows = feasible_regions(stats,config,ns=[4,8,16])
    write_csv(folder/'feasible_regions.csv',rows)
    write_csv(folder/'feasible_regions_N4_8_16.csv',subset_rows)
    matched = []
    chosen_region,chosen_matches = (all_region,matches) if all_region['sufficient'] else (subset_region,subset_matches)
    if chosen_region['sufficient']:
        for n,indices in chosen_matches.items():
            for idx in select_diverse(indices,combinations[n],stats[n],chosen_region['target'],config):
                matched.append(selected_record(scene_id,'E1',n,idx,combinations[n][idx],stats[n],overlaps,
                                               metadata['frames'],config,chosen_region['target']))
    contrasts = {}
    for name,vary in [('E2','O_mean'),('E3','C')]:
        contrast = conditional_contrast(combinations[8],stats[8],config,vary)
        contrasts[name] = contrast
        if contrast:
            for idx in contrast['indices']:
                matched.append(selected_record(scene_id,name,8,idx,combinations[8][idx],stats[8],overlaps,
                                               metadata['frames'],config))
    marginal = {}
    for variable,eps in [('O_mean',config['epsilon_O']),('C',config['epsilon_C'])]:
        values = np.arange(0,1+eps/2,eps/2)
        counts = np.array([[np.count_nonzero(np.abs(stats[n][variable]-t)<=eps) for n in stats] for t in values])
        i = int(np.argmax(counts.min(axis=1)))
        marginal[variable] = dict(target=float(values[i]),counts=counts[i].tolist(),max_min_count=int(counts[i].min()))
    if all_region['sufficient']:
        decision = 'A'
    elif subset_region['sufficient']:
        decision = 'B'
    elif all_region['max_min_count'] > 0:
        decision = 'F'
    elif marginal['O_mean']['max_min_count']>=config['min_matches_per_N'] and marginal['C']['max_min_count']>=config['min_matches_per_N']:
        decision = 'C/D: both marginal matches exist but no joint match found'
    elif marginal['O_mean']['max_min_count']>=config['min_matches_per_N']:
        decision = 'C'
    elif marginal['C']['max_min_count']>=config['min_matches_per_N']:
        decision = 'D'
    else:
        decision = 'E'
    local = {}
    if not all_region['sufficient']:
        target = np.array(all_region['target'])
        local = {str(n):local_exchange(combinations[n],stats[n],bits,overlaps,len(universe),target,config)
                 for n in combinations}
    summary = dict(scene_id=scene_id,reference_voxels=len(universe),view_voxel_counts=[b.bit_count() for b in bits],
                   ranges={str(n):dict(count=len(combinations[n]), O_min=float(stats[n]['O_mean'].min()),
                                      O_max=float(stats[n]['O_mean'].max()), C_min=float(stats[n]['C'].min()),
                                      C_max=float(stats[n]['C'].max())) for n in stats},
                   all_N=all_region,N4_8_16=subset_region,marginal_matching=marginal,contrasts=contrasts,
                   decision_case=decision,local_exchange=local,search_seconds=timings,
                   matched_sets=matched,
                   sensitivity_note='Same candidate frames and combinations at each scale; denominator recomputed per scale only.')
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    (folder/'matched_view_sets.json').write_text(json.dumps(matched,indent=2))
    if detailed:
        for n,combos in combinations.items():
            rows = []
            for idx,combo in enumerate(combos):
                graph = graph_metrics(overlaps[np.ix_(combo,combo)],config['connectivity_thresholds'])
                rows.append(dict(scene_id=scene_id,N=n,combination_index=idx,
                                 candidate_indices=' '.join(map(str,combo)),
                                 image_ids=' '.join(metadata['frames'][int(i)]['rgb_id'] for i in combo),
                                 **{k:float(v[idx]) for k,v in stats[n].items()},
                                 baseline_normalized_mean=float(stats[n]['baseline_mean'][idx]/metadata['scene_diagonal_m']),**graph))
            write_csv(folder/f'combination_stats_N{n}.csv',rows)
    return stats,summary
