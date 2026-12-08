"""Independently verify saved SceneFun3D E0 selections from raw surface IDs.

No experiment code is imported and no files are changed. Main voxel cases are
recomputed with NumPy set operations; visibility sensitivity cases have no saved
per-frame ID sets and therefore receive statistical consistency checks only.
Prints a JSON summary. Exit codes: 0=passed (possibly with stated limitations),
1=invariant failure, 2=missing/incomplete input or no completed run.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class Checks:
    def __init__(self):
        self.count = 0
        self.errors = []

    def require(self, condition, message, **details):
        self.count += 1
        if not bool(condition):
            self.errors.append(dict(message=message, **details))
        return bool(condition)

    def close(self, actual, expected, message, tolerance, **details):
        actual, expected = float(actual), float(expected)
        return self.require(np.isfinite(actual) and np.isfinite(expected)
                            and abs(actual-expected) <= tolerance,
                            message, actual=actual, expected=expected, **details)


def load_json(path):
    return json.loads(Path(path).read_text())


def json_safe(value):
    """Keep corrupt NaN/Inf diagnostics valid JSON instead of crashing output."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def id_array(values, label, checks):
    values = np.asarray(values)
    if not checks.require(values.ndim == 1 and values.dtype.kind in 'iu',
                          'Surface IDs must be a one-dimensional integer array', input=label):
        raise ValueError(f'Invalid surface-ID array: {label}')
    if not checks.require(np.all(values >= 0), 'Negative surface ID', input=label):
        raise ValueError(f'Negative surface ID: {label}')
    unique = np.unique(values)
    checks.require(len(unique) == len(values), 'Repeated surface IDs in one saved set', input=label)
    return unique.astype(np.int64, copy=False)


def set_union(arrays):
    return np.unique(np.concatenate(arrays)) if arrays else np.empty(0, dtype=np.int64)


def digest_ids(values):
    return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


def surface_folder(run, size):
    for key, value in run.get('surfaces', {}).items():
        if abs(float(key)-size) < 1e-9:
            return value['surface_folder']
    return f'surface_{size:.3f}'


def load_reference(output, folder, metadata, checks):
    visibility_path = output/folder/'reference_visibility.npz'
    universe_path = output/folder/'reference_universe.npz'
    missing = [str(p) for p in (visibility_path, universe_path) if not p.is_file()]
    if missing:
        return None, missing
    count = len(metadata['reference_frame_ids'])
    with np.load(visibility_path, allow_pickle=False) as saved:
        names = {name for name in saved.files if re.fullmatch(r'view_\d+', name)}
        expected = {f'view_{i}' for i in range(count)}
        if not checks.require(names == expected, 'Reference visibility inventory does not match frames',
                              folder=folder, expected_count=count, actual_count=len(names)):
            raise ValueError(f'Reference visibility inventory differs: {folder}')
        sets = [id_array(saved[f'view_{i}'], f'{folder}/view_{i}', checks) for i in range(count)]
        if 'cache_key' in saved and metadata.get('cache_key'):
            checks.require(str(saved['cache_key']) == metadata['cache_key'],
                           'Reference visibility cache key differs from metadata', folder=folder)
    universe = set_union(sets)
    checks.require(len(universe) > 0, 'Empty recomputed reference universe', folder=folder)
    with np.load(universe_path, allow_pickle=False) as saved:
        persisted = id_array(saved['surface_indices'], str(universe_path), checks)
        checks.require(np.array_equal(universe, persisted),
                       'Saved universe differs from union of ALL reference-frame ID sets', folder=folder)
        if 'reference_count' in saved:
            checks.require(int(saved['reference_count']) == len(universe),
                           'Saved reference_count differs from raw-set union', folder=folder)
        if 'frame_ids' in saved:
            checks.require(list(map(str, saved['frame_ids'])) == list(map(str, metadata['reference_frame_ids'])),
                           'Saved reference frame order differs from metadata', folder=folder)
    return dict(sets=sets, universe=universe, count=len(universe),
                sha256=digest_ids(universe), folder=folder), []


def metric_values(indices, candidate_reference_indices, reference, pair_cache):
    """Use raw integer IDs, not the experiment's packed bitsets or IoU matrix."""
    refs = [candidate_reference_indices[index] for index in indices]
    values = []
    for left, right in itertools.combinations(refs, 2):
        key = tuple(sorted((left, right)))
        if key not in pair_cache:
            a, b = reference['sets'][left], reference['sets'][right]
            intersection = len(np.intersect1d(a, b, assume_unique=True))
            union = len(a)+len(b)-intersection
            pair_cache[key] = intersection/union if union else 0.
        values.append(pair_cache[key])
    union = set_union([reference['sets'][index] for index in refs])
    return float(np.mean(values)), len(union)/reference['count']


def check_residuals(record, summary, config, values, checks, tolerance, context):
    experiment = record['experiment_id']
    if experiment == 'E1':
        target = summary['E1_target']
        checks.require(len(target) == 2, 'E1 target must have O and C', **context)
        if 'target' in record:
            checks.require(np.allclose(record['target'], target, atol=tolerance, rtol=0),
                           'E1 record target differs from actual selected E1 target', **context)
        residuals = (values['O_mean']-target[0], values['C']-target[1])
        for key, residual, eps in zip(('O', 'C'), residuals,
                                     (config['epsilon_O'], config['epsilon_C'])):
            checks.close(record[f'fixed_residual_{key}'], residual,
                         'E1 saved fixed residual is incorrect', tolerance, metric=key, **context)
            checks.require(abs(residual) <= eps+tolerance,
                           'E1 actual fixed value lies outside matching band', metric=key, **context)
        if 'matching_error' in record:
            expected = sum((r/config[f'epsilon_{key}'])**2 for key, r in zip(('O', 'C'), residuals))
            checks.close(record['matching_error'], expected, 'E1 matching error is incorrect', tolerance, **context)
        return
    expected_fixed = 'C' if experiment == 'E2' else 'O_mean'
    expected_varied = 'O_mean' if experiment == 'E2' else 'C'
    contrast = summary['contrasts'][experiment]
    checks.require(record['N'] == 8, 'E2/E3 must hold N=8', **context)
    checks.require(record['fixed_variable'] == contrast['fixed_variable'] == expected_fixed,
                   'Wrong fixed variable for experiment', **context)
    checks.require(record['varied_variable'] == contrast['varied_variable'] == expected_varied,
                   'Wrong varied variable for experiment', **context)
    target = float(contrast['fixed_target'])
    eps = float(contrast['fixed_tolerance'])
    checks.close(record['fixed_target'], target, 'Saved fixed target differs from contrast', tolerance, **context)
    checks.close(record['fixed_tolerance'], eps, 'Saved fixed tolerance differs from contrast', tolerance, **context)
    residual = values[expected_fixed]-target
    checks.close(record['fixed_residual'], residual, 'Saved fixed residual is incorrect', tolerance, **context)
    within = abs(residual) <= eps+tolerance
    checks.require(within, 'Actual fixed variable lies outside matching band', **context)
    checks.require(bool(record['within_fixed_tolerance']) == within,
                   'within_fixed_tolerance flag disagrees with actual residual', **context)
    level = next((item for item in contrast['levels'] if item['level'] == record['level']), None)
    if not checks.require(level is not None, 'Record level is absent from contrast metadata', **context):
        return
    checks.close(record['varied_target'], level['target'], 'Saved varied target differs from level', tolerance, **context)
    checks.close(record['varied_residual'], values[expected_varied]-level['target'],
                 'Saved varied residual is incorrect', tolerance, **context)


def verify_case(output, name, item, run, metadata, references, checks, tolerance):
    start_errors = len(checks.errors)
    case = dict(case=name, status='not_run', selected_records=0,
                independent_recomputed_records=0, statistics_checked_records=0,
                missing_inputs=[], limitations=[])
    path = output/item.get('summary_path', f'{name}/summary.json')
    selected_path = path.parent/'matched_view_sets.json'
    if not path.is_file() or not selected_path.is_file():
        case['missing_inputs'] = [str(p) for p in (path, selected_path) if not p.is_file()]
        return case
    summary, records = load_json(path), load_json(selected_path)
    if not isinstance(records, list):
        raise ValueError(f'{selected_path} must contain a list')
    checks.require(records == summary.get('matched_sets'),
                   'Case selection file differs from summary matched_sets', case=name)
    case['selected_records'] = len(records)
    m = int(summary['candidate_count'])
    parsed = re.fullmatch(r'candidate(\d+)/(?:voxel_([0-9.]+)|visibility_([^/]+))', name)
    if not checks.require(parsed is not None, 'Unrecognized case path', case=name):
        return case
    checks.require(m == int(parsed.group(1)), 'Candidate count differs from case path', case=name)
    checks.require(0 < m <= len(metadata['frames']), 'Candidate count exceeds metadata inventory', case=name)
    candidate_refs = metadata['candidate_reference_indices'][:m]
    reference = None
    if parsed.group(2):
        size = float(parsed.group(2))
        folder = surface_folder(run, size)
        case['mode'] = 'independent_raw_surface_ID_sets'
        case['denominator_group'] = f'voxel_{size:.3f}'
        if folder not in references:
            references[folder] = load_reference(output, folder, metadata, checks)
        reference, missing = references[folder]
        case['missing_inputs'].extend(missing)
        if reference is not None:
            denominator, universe_hash = reference['count'], reference['sha256']
            checks.require(int(summary['reference_count']) == denominator,
                           'Case denominator differs from full reference-frame union', case=name)
            actual_union = set_union([reference['sets'][i] for i in candidate_refs])
            checks.require(int(summary['candidate_union_count']) == len(actual_union),
                           'Candidate union count differs from raw reference ID sets', case=name)
            checks.close(summary['candidate_union_coverage'], len(actual_union)/denominator,
                         'Candidate union coverage is incorrect', tolerance, case=name)
            checks.require(summary['view_voxel_counts'] == [len(reference['sets'][i]) for i in candidate_refs],
                           'Per-view visible element counts differ from raw ID sets', case=name)
        else:
            denominator, universe_hash = int(summary['reference_count']), None
            case['limitations'].append('Missing raw reference sets: no independent O/C recomputation for this case.')
    else:
        case['mode'] = 'saved_statistics_consistency_only'
        case['denominator_group'] = f'visibility_{parsed.group(3)}'
        case['limitations'].append('No saved per-frame raw ID sets for this visibility threshold; O/C are NOT independently recomputed.')
        denominator = int(summary['reference_count'])
        if not checks.require(denominator > 0, 'Nonpositive denominator', case=name):
            raise ValueError(f'Nonpositive denominator: {name}')
        universe_path = path.parent/'reference_universe.npz'
        if universe_path.is_file():
            with np.load(universe_path, allow_pickle=False) as saved:
                universe = id_array(saved['surface_indices'], str(universe_path), checks)
                universe_hash = digest_ids(universe)
                checks.require(len(universe) == denominator,
                               'Sensitivity universe size differs from reported denominator', case=name)
        else:
            universe_hash = None
            case['missing_inputs'].append(str(universe_path))
        checks.require(0 <= int(summary['candidate_union_count']) <= denominator,
                       'Sensitivity candidate union count is out of range', case=name)
        checks.close(summary['candidate_union_coverage'], int(summary['candidate_union_count'])/denominator,
                     'Sensitivity coverage ratio disagrees with saved counts', tolerance, case=name)
    checks.require(denominator > 0, 'Nonpositive denominator', case=name)
    case.update(candidate_count=m, reference_count=denominator, reference_universe_sha256=universe_hash)
    stat_cache, pair_cache, seen, actual_by_id = {}, {}, {}, {}
    max_o_error = max_c_error = 0.
    for ordinal, record in enumerate(records):
        context = dict(case=name, example=record.get('example_id', ordinal))
        experiment = record.get('experiment_id')
        if not checks.require(experiment in ('E1', 'E2', 'E3'), 'Unknown experiment ID', **context):
            continue
        n, indices = record.get('N'), record.get('candidate_indices')
        valid = (integer(n) and n >= 2 and isinstance(indices, list)
                 and len(indices) == n and all(integer(i) and 0 <= i < m for i in indices)
                 and len(set(indices)) == len(indices))
        if not checks.require(valid, 'N, camera uniqueness or candidate indices are invalid', **context):
            continue
        expected_images = [str(metadata['frames'][i]['rgb_id']) for i in indices]
        checks.require(list(map(str, record['image_ids'])) == expected_images,
                       'Image IDs do not match candidate indices', **context)
        identity = (experiment, tuple(sorted(indices)))
        checks.require(identity not in seen, 'A combination is repeated within an experiment',
                       previous_level=seen.get(identity), level=record['level'], **context)
        seen[identity] = record['level']
        values = {key: float(record[key]) for key in ('O_mean', 'C')}
        for key, value in values.items():
            checks.require(np.isfinite(value) and -tolerance <= value <= 1+tolerance,
                           'Saved O/C is not finite or outside [0,1]', metric=key, **context)
        if n not in stat_cache:
            stats_path = path.parent/f'combination_stats_N{n}.npz'
            if stats_path.is_file():
                with np.load(stats_path, allow_pickle=False) as saved:
                    stat_cache[n] = {key: saved[key].copy() for key in ('combinations', 'O_mean', 'C', 'reference_count')}
            else:
                stat_cache[n] = None
                case['missing_inputs'].append(str(stats_path))
        saved = stat_cache[n]
        if saved is not None:
            index = record.get('combination_index')
            if checks.require(integer(index) and 0 <= index < len(saved['combinations']),
                              'Invalid saved combination index', **context):
                checks.require(tuple(sorted(map(int, saved['combinations'][index]))) == tuple(sorted(indices)),
                               'Combination row differs from selected candidate indices', **context)
                checks.require(int(saved['reference_count']) == denominator,
                               'Combination statistics use another denominator', **context)
                for key in ('O_mean', 'C'):
                    checks.close(record[key], saved[key][index], 'Selected metric differs from combination statistics',
                                 tolerance, metric=key, **context)
                case['statistics_checked_records'] += 1
        if reference is not None:
            actual_o, actual_c = metric_values(indices, candidate_refs, reference, pair_cache)
            max_o_error = max(max_o_error, abs(actual_o-values['O_mean']))
            max_c_error = max(max_c_error, abs(actual_c-values['C']))
            checks.close(record['O_mean'], actual_o, 'Mean pairwise IoU differs from raw-ID recomputation', tolerance, **context)
            checks.close(record['C'], actual_c, 'Coverage differs from raw-ID fixed-universe recomputation', tolerance, **context)
            values = dict(O_mean=actual_o, C=actual_c)
            case['independent_recomputed_records'] += 1
        actual_by_id[ordinal] = values
        check_residuals(record, summary, run['config'], values, checks, tolerance, context)
    for experiment in ('E2', 'E3'):
        contrast = summary.get('contrasts', {}).get(experiment)
        if contrast is None:
            continue
        groups = [record for record in records if record['experiment_id'] == experiment]
        checks.require([r['combination_index'] for r in groups] == contrast['indices'],
                       'Contrast selected indices differ from exported records', case=name, experiment=experiment)
        level_actuals = []
        for level in contrast['levels']:
            selected = [(i, r) for i, r in enumerate(records)
                        if r['experiment_id'] == experiment and r['level'] == level['level']]
            checks.require([r['combination_index'] for _, r in selected] == level['selected_indices'],
                           'Level indices differ from exported records', case=name, experiment=experiment, level=level['level'])
            if not selected or any(i not in actual_by_id for i, _ in selected):
                continue
            varied = [actual_by_id[i][contrast['varied_variable']] for i, _ in selected]
            fixed = [actual_by_id[i][contrast['fixed_variable']] for i, _ in selected]
            context = dict(case=name, experiment=experiment, level=level['level'])
            expected = dict(actual_min=min(varied), actual_max=max(varied), actual_median=float(np.median(varied)),
                            fixed_min=min(fixed), fixed_max=max(fixed),
                            max_fixed_residual=max(abs(x-contrast['fixed_target']) for x in fixed))
            for key, value in expected.items():
                checks.close(level[key], value, 'Level summary differs from selected records', tolerance, field=key, **context)
            level_actuals.append(expected)
        if level_actuals:
            gaps = [right['actual_min']-left['actual_max'] for left, right in zip(level_actuals, level_actuals[1:])]
            checks.require(np.allclose(gaps, contrast['adjacent_observed_gaps'], atol=tolerance, rtol=0),
                           'Adjacent level gap summary is incorrect', case=name, experiment=experiment)
            span = level_actuals[-1]['actual_median']-level_actuals[0]['actual_median'] if len(level_actuals) >= 2 else 0.
            checks.close(contrast['actual_median_contrast'], span,
                         'Selected median contrast is incorrect', tolerance, case=name, experiment=experiment)
    case.update(max_abs_O_recomputation_error=max_o_error if reference is not None else None,
                max_abs_C_recomputation_error=max_c_error if reference is not None else None,
                error_count=len(checks.errors)-start_errors,
                no_selected_examples=not bool(records))
    case['status'] = ('failed' if case['error_count'] else 'partial_missing_inputs' if case['missing_inputs']
                      else 'passed_with_limitations' if case['limitations'] else 'passed')
    return case


def verify(output, tolerance):
    checks = Checks()
    required = [output/'run_summary.json', output/'candidate_metadata.json']
    missing = [str(path) for path in required if not path.is_file()]
    report = dict(status='not_run', output_root=str(output), checks_run=0, missing_inputs=missing,
                  cases=[], denominator_consistency=[], errors=[],
                  limitations=['This verifies saved set statistics and camera counts, not dataset calibration or reconstruction quality.',
                               'Raster figure markers are not counted independently; N and unique selected camera indices are checked.',
                               'Different voxel scales and visibility thresholds define different universes; only equal-definition cases share a denominator.'])
    if missing:
        report['reason'] = 'No completed run is available: required result manifests are missing.'
        return report, 2
    run, metadata = load_json(required[0]), load_json(required[1])
    frames, reference_frames = metadata['frames'], metadata['reference_frames']
    refs, reference_ids = metadata['candidate_reference_indices'], metadata['reference_frame_ids']
    checks.require(len(reference_frames) == len(reference_ids), 'Reference frame inventory lengths differ')
    valid_refs = (len(refs) == len(frames) and all(integer(i) and 0 <= i < len(reference_ids) for i in refs)
                  and len(set(refs)) == len(refs))
    if not checks.require(valid_refs, 'Candidate-to-reference mapping is invalid'):
        report.update(status='failed', checks_run=checks.count, errors=checks.errors)
        return report, 1
    checks.require([str(f['rgb_id']) for f in reference_frames] == list(map(str, reference_ids)),
                   'Reference frame IDs differ from reference frame records')
    checks.require([str(f['rgb_id']) for f in frames] == [str(reference_ids[i]) for i in refs],
                   'Candidate frame order differs from candidate-to-reference mapping')
    for key in ('cache_key', 'candidate_reference_indices', 'reference_frame_ids'):
        checks.require(run['metadata'][key] == metadata[key], 'Run metadata differs from candidate_metadata', field=key)
    references = {}
    for name, item in run.get('cases', {}).items():
        try:
            report['cases'].append(verify_case(output, name, item, run, metadata, references, checks, tolerance))
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
            checks.require(False, 'Case verification could not finish', case=name, exception=f'{type(exc).__name__}: {exc}')
            report['cases'].append(dict(case=name, status='failed', exception=f'{type(exc).__name__}: {exc}'))
    groups = {}
    for case in report['cases']:
        if case.get('reference_universe_sha256'):
            groups.setdefault(case['denominator_group'], []).append(case)
    for group, cases in groups.items():
        signatures = {(case['reference_count'], case['reference_universe_sha256']) for case in cases}
        same = len(signatures) == 1
        checks.require(same, 'Equal-definition candidate pools use different reference universes', group=group)
        report['denominator_consistency'].append(dict(group=group, candidate_counts=[c['candidate_count'] for c in cases],
            reference_counts=[c['reference_count'] for c in cases], identical_surface_ID_universe=same,
            cross_pool_comparison_performed=len(cases) > 1))
    incomplete = not report['cases'] or any(c['status'] in ('not_run', 'partial_missing_inputs') for c in report['cases'])
    limited = any(c.get('limitations') for c in report['cases'])
    report.update(checks_run=checks.count, errors=checks.errors,
                  independently_recomputed_records=sum(c.get('independent_recomputed_records', 0) for c in report['cases']),
                  statistics_checked_records=sum(c.get('statistics_checked_records', 0) for c in report['cases']))
    report['status'] = ('failed' if checks.errors else 'partial_missing_inputs' if incomplete
                        else 'passed_with_limitations' if limited else 'passed')
    return report, 1 if checks.errors else 2 if incomplete else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=ROOT/'outputs/scenefun3d_pilot')
    parser.add_argument('--tolerance', type=float, default=1e-10,
                        help='Absolute numerical comparison tolerance; not an O/C matching band.')
    args = parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error('--tolerance must be finite and positive')
    try:
        report, code = verify(args.output_root.resolve(), args.tolerance)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
        report, code = dict(status='failed', reason='Could not read or validate result manifests.',
                            exception=f'{type(exc).__name__}: {exc}'), 1
    print(json.dumps(json_safe(report), indent=2, ensure_ascii=False, allow_nan=False))
    return code


if __name__ == '__main__':
    sys.exit(main())
