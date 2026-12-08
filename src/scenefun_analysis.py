"""Finite-search E0 analysis on one fixed reference-surface universe.

This module intentionally leaves the historical TUM implementation untouched.
Coverage always uses the supplied reference_count, even when candidate cameras
see only a strict subset of that universe. Multiple sets are dependent examples,
not independent scene-level replications.
"""
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .geometry import pair_geometry
from .search import evaluate, feasible_regions, selected_record, select_diverse


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False, default=_json_default))


def _write_rows(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def _unique_combination_indices(combinations):
    """Ignore duplicated input combinations when choosing contrast examples."""
    seen, indices = set(), []
    for index, row in enumerate(combinations):
        key = tuple(sorted(map(int, row)))
        if key not in seen:
            seen.add(key)
            indices.append(index)
    return np.asarray(indices, dtype=int)


def surface_conditional_contrast(combinations, stats, config, vary):
    """Find a wide observed contrast with one other metric held in a band.

    Targets describe an exploratory low/mid/high comparison. Nearest-target
    partitions prohibit reuse across levels even if target neighborhoods overlap.
    We explicitly report overlap and weak separation rather than using a strict
    three-level admission rule to suppress useful two-level examples.
    """
    if vary not in ("O_mean", "C"):
        raise ValueError("vary must be O_mean or C")
    fixed = "C" if vary == "O_mean" else "O_mean"
    fixed_eps = float(config["epsilon_C"] if fixed == "C" else config["epsilon_O"])
    varied_eps = float(config["epsilon_O"] if vary == "O_mean" else config["epsilon_C"])
    unique = _unique_combination_indices(combinations)
    if len(unique) < 2:
        return None
    fixed_values = np.asarray(stats[fixed])
    varied_values = np.asarray(stats[vary])
    valid = unique[np.isfinite(fixed_values[unique]) & np.isfinite(varied_values[unique])]
    if len(valid) < 2:
        return None
    values = fixed_values[valid]
    targets = np.unique(np.r_[np.arange(values.min(), values.max()+fixed_eps/2,
                                        fixed_eps/2), np.median(values)])
    best = None
    # First choose the largest robust observed span; no change in tolerances is
    # made to manufacture a desired outcome.
    for target in targets:
        ids = valid[np.abs(fixed_values[valid]-target) <= fixed_eps+1e-12]
        if len(ids) < 2:
            continue
        lo, hi = np.quantile(varied_values[ids], [.05, .95])
        span = float(hi-lo)
        score = (span, len(ids))
        if best is None or score > best[0]:
            best = (score, float(target), ids, float(lo), float(hi))
    if best is None:
        return None
    _, target, ids, lo, hi = best
    if hi-lo <= 1e-12:
        # Quantiles may coincide despite isolated extrema. Keep the limitation
        # visible rather than claiming a three-level comparison.
        lo, hi = float(varied_values[ids].min()), float(varied_values[ids].max())
    nominal_targets = np.linspace(lo, hi, 3)
    assignment = np.argmin(np.abs(varied_values[ids, None]-nominal_targets[None]), axis=1)
    levels, selected = [], []
    for part, (label, varied_target) in enumerate(zip(("low", "mid", "high"), nominal_targets)):
        partition = ids[assignment == part]
        near = partition[np.abs(varied_values[partition]-varied_target) <= varied_eps+1e-12]
        if not len(near):
            continue
        target_xy = [float(varied_target), target] if vary == "O_mean" else [target, float(varied_target)]
        chosen = select_diverse(near, combinations, stats, target_xy, config)
        actual = varied_values[chosen]
        fixed_actual = fixed_values[chosen]
        levels.append(dict(level=label, target=float(varied_target), count=int(len(near)),
                           partition_count=int(len(partition)), selected_indices=list(map(int, chosen)),
                           actual_min=float(actual.min()), actual_max=float(actual.max()),
                           actual_median=float(np.median(actual)),
                           fixed_min=float(fixed_actual.min()), fixed_max=float(fixed_actual.max()),
                           max_fixed_residual=float(np.max(np.abs(fixed_actual-target)))))
        selected.extend(map(int, chosen))
    # Keep canonical identity protection explicit, even if callers supplied
    # duplicated rows or future selection code changes.
    selected_keys = [tuple(sorted(map(int, combinations[index]))) for index in selected]
    if len(selected_keys) != len(set(selected_keys)):
        raise AssertionError("A combination was reused across contrast levels")
    gaps = [float(right["actual_min"]-left["actual_max"])
            for left, right in zip(levels, levels[1:])]
    target_gaps = [float(right["target"]-left["target"])
                   for left, right in zip(levels, levels[1:])]
    nominal_overlap = any(gap < 2*varied_eps-1e-12 for gap in target_gaps)
    separated = len(levels) >= 2 and all(gap > 1e-12 for gap in gaps)
    if len(levels) == 3 and separated and not nominal_overlap:
        status = "three_level_separated"
    elif len(levels) == 2 and separated and not nominal_overlap:
        status = "two_level_separated"
    elif len(levels) >= 2:
        status = "weak_contrast"
    else:
        status = "no_distinct_contrast"
    actual_span = (float(varied_values[selected].max()-varied_values[selected].min())
                   if selected else 0.)
    median_contrast = (float(levels[-1]["actual_median"]-levels[0]["actual_median"])
                       if len(levels) >= 2 else 0.)
    return dict(fixed_variable=fixed, fixed_target=target, fixed_tolerance=fixed_eps,
                varied_variable=vary, varied_tolerance=varied_eps, contrast=float(hi-lo),
                actual_selected_span=actual_span, actual_median_contrast=median_contrast,
                band_count=int(len(ids)), levels=levels, indices=selected,
                adjacent_observed_gaps=gaps, nominal_neighborhoods_overlap=nominal_overlap,
                selected_combinations_unique=True, status=status,
                found=bool(len(levels) >= 2 and median_contrast > 1e-12),
                sufficient=bool(status == "three_level_separated"),
                note="Finite-search conditional comparison; shared frames and other geometric differences remain.")


def _shared_frame_rows(records):
    rows = []
    for left_index, right_index in itertools.combinations(range(len(records)), 2):
        left, right = records[left_index], records[right_index]
        if left["experiment_id"] != right["experiment_id"]:
            continue
        a, b = set(left["candidate_indices"]), set(right["candidate_indices"])
        rows.append(dict(experiment=left["experiment_id"], example_a=left["example_id"],
                         example_b=right["example_id"], shared_frames=len(a & b),
                         frame_jaccard=len(a & b)/len(a | b),
                         shared_fraction_of_smaller=len(a & b)/min(len(a), len(b))))
    return rows


def analyze_surface_case(scene_id, combinations, overlaps, bits, reference_count,
                         poses, metadata, config, folder):
    """Evaluate sampled combinations and write a self-contained case summary.

    ``reference_count`` is |U| for the frozen reference frames, NOT the union
    cardinality of the current candidate pool. No cached inputs are read here.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reference_count = int(reference_count)
    if reference_count <= 0:
        raise ValueError("reference_count must be positive")
    if len(bits) != len(metadata["frames"]) or len(poses) != len(bits):
        raise ValueError("Frame, pose and visibility inventories must align")
    candidate_union = 0
    for bitset in bits:
        if int(bitset) < 0:
            raise ValueError("Visibility bitsets must be nonnegative")
        candidate_union |= int(bitset)
    if candidate_union.bit_count() > reference_count:
        raise ValueError("Candidate visibility exceeds the frozen reference universe")
    baseline, rotation = pair_geometry(np.asarray(poses))
    resolved = dict(config)
    resolved.setdefault("repeats", 3)
    resolved.setdefault("min_matches_per_N", 1)
    resolved.setdefault("connectivity_thresholds", [0., .01, .05])
    stats, timings, clean_combinations = {}, {}, {}
    for raw_n, raw_combos in sorted(combinations.items()):
        n, combos = int(raw_n), np.asarray(raw_combos, dtype=np.int32)
        if combos.ndim != 2 or combos.shape[1] != n or n < 2 or not len(combos):
            raise ValueError(f"Invalid or empty combinations for N={n}")
        if np.any(combos < 0) or np.any(combos >= len(bits)):
            raise ValueError("Combination index outside candidate inventory")
        if any(len(set(map(int, row))) != n for row in combos):
            raise ValueError("A combination contains a repeated camera")
        stats[n], timings[n] = evaluate(combos, overlaps, bits, reference_count, baseline, rotation)
        clean_combinations[n] = combos
        np.savez_compressed(folder/f"combination_stats_N{n}.npz", combinations=combos,
                            cache_key=str(metadata.get("cache_key", "uncached")),
                            reference_count=reference_count, **stats[n])
        def csv_rows():
            for index, combo in enumerate(combos):
                yield dict(scene_id=scene_id, N=n, combination_index=index,
                           candidate_indices=" ".join(map(str, combo)),
                           image_ids=" ".join(str(metadata["frames"][int(i)]["rgb_id"]) for i in combo),
                           **{key: float(value[index]) for key, value in stats[n].items()})
        _write_rows(folder/f"combination_stats_N{n}.csv", csv_rows())
        print(f"SURFACE SEARCH {scene_id} {folder.name} N={n}: {len(combos)} combinations, "
              f"{timings[n]:.2f}s, fixed |U|={reference_count}", flush=True)
    combinations = clean_combinations
    ns = list(stats)
    primary_ns = [n for n in (4, 8, 16) if n in stats]
    if not primary_ns:
        primary_ns = ns
    all_region, all_matches, all_rows = feasible_regions(stats, resolved, ns=ns)
    primary_region, primary_matches, primary_rows = feasible_regions(stats, resolved, ns=primary_ns)
    all_region["N_values"], primary_region["N_values"] = ns, primary_ns
    primary_region["missing_primary_N_values"] = [n for n in (4, 8, 16) if n not in stats]
    _write_rows(folder/"feasible_regions.csv", all_rows)
    _write_rows(folder/"feasible_regions_N4_8_16.csv", primary_rows)
    chosen_region, chosen_matches, chosen_ns = primary_region, primary_matches, primary_ns
    e1_status = "primary_N_levels_found" if primary_region["max_min_count"] else "not_found_in_sampled_sets"
    if primary_region["max_min_count"] == 0 and len(primary_ns) > 2:
        partial = []
        for pair in itertools.combinations(primary_ns, 2):
            region, matches, _ = feasible_regions(stats, resolved, ns=list(pair))
            partial.append((region["max_min_count"], region, matches, list(pair)))
        if partial:
            count, region, matches, pair = max(partial, key=lambda item: item[0])
            if count:
                chosen_region, chosen_matches, chosen_ns = region, matches, pair
                e1_status = "partial_N_levels_found"
    matched = []
    if chosen_region["max_min_count"] > 0:
        target = np.asarray(chosen_region["target"])
        # N=2 is supplementary at the PRIMARY target, not a reason to replace
        # a useful N4/8/16 target with a much narrower compromise.
        if 2 in stats and 2 not in chosen_matches:
            extra = np.flatnonzero((np.abs(stats[2]["O_mean"]-target[0]) <= resolved["epsilon_O"]+1e-12)
                                   & (np.abs(stats[2]["C"]-target[1]) <= resolved["epsilon_C"]+1e-12))
            chosen_matches = {**chosen_matches, 2: extra}
        for n, indices in sorted(chosen_matches.items()):
            for index in select_diverse(indices, combinations[n], stats[n], target, resolved):
                record = selected_record(scene_id, "E1", n, index, combinations[n][index], stats[n],
                                         overlaps, metadata["frames"], resolved, target)
                record.update(level=f"N{n}", fixed_residual_O=record["O_mean"]-float(target[0]),
                              fixed_residual_C=record["C"]-float(target[1]),
                              supplementary=bool(n == 2 and n not in chosen_ns))
                matched.append(record)
    contrasts = {}
    for experiment, vary in (("E2", "O_mean"), ("E3", "C")):
        contrast = (surface_conditional_contrast(combinations[8], stats[8], resolved, vary)
                    if 8 in stats else None)
        contrasts[experiment] = contrast
        if contrast is None:
            continue
        for level in contrast["levels"]:
            for index in level["selected_indices"]:
                record = selected_record(scene_id, experiment, 8, index, combinations[8][index],
                                         stats[8], overlaps, metadata["frames"], resolved)
                fixed = contrast["fixed_variable"]
                record.update(level=level["level"], fixed_variable=fixed,
                              fixed_target=contrast["fixed_target"],
                              fixed_tolerance=contrast["fixed_tolerance"],
                              fixed_residual=record[fixed]-contrast["fixed_target"],
                              varied_variable=vary, varied_target=level["target"],
                              varied_residual=record[vary]-level["target"],
                              within_fixed_tolerance=bool(abs(record[fixed]-contrast["fixed_target"])
                                                         <= contrast["fixed_tolerance"]+1e-12))
                matched.append(record)
    for index, record in enumerate(matched):
        record["example_id"] = f"{record['experiment_id']}_{record['level']}_{index:02d}"
    tolerance_sensitivity = []
    if config.get("tolerance_sensitivity", True):
        for factor in (.5, 1., 1.5):
            sensitive = {**resolved, "epsilon_O": resolved["epsilon_O"]*factor,
                         "epsilon_C": resolved["epsilon_C"]*factor}
            region, _, _ = feasible_regions(stats, sensitive, ns=primary_ns)
            tolerance_sensitivity.append(dict(factor=factor, epsilon_O=sensitive["epsilon_O"],
                                              epsilon_C=sensitive["epsilon_C"], **region))
    selected_rows = []
    for record in matched:
        selected_rows.append(dict(example_id=record["example_id"], experiment=record["experiment_id"],
                                  level=record["level"], N=record["N"], O_mean=record["O_mean"], C=record["C"],
                                  fixed_residual_O=record.get("fixed_residual_O", ""),
                                  fixed_residual_C=record.get("fixed_residual_C", ""),
                                  fixed_variable=record.get("fixed_variable", ""),
                                  fixed_residual=record.get("fixed_residual", ""),
                                  candidate_indices=" ".join(map(str, record["candidate_indices"])),
                                  image_ids=" ".join(map(str, record["image_ids"]))))
    shared_rows = _shared_frame_rows(matched)
    _write_rows(folder/"selected_examples.csv", selected_rows)
    _write_rows(folder/"selected_example_frame_sharing.csv", shared_rows)
    summary = dict(scene_id=scene_id, cache_key=str(metadata.get("cache_key", "uncached")),
                   metric_definition="mean_pairwise_fixed_reference_surface_IoU_and_reference_pool_coverage",
                   candidate_count=len(bits), reference_voxels=reference_count,
                   reference_count=reference_count,
                   candidate_union_count=candidate_union.bit_count(),
                   candidate_union_coverage=candidate_union.bit_count()/reference_count,
                   view_voxel_counts=[int(bitset).bit_count() for bitset in bits],
                   coverage_denominator="Frozen |union of visible surface IDs over reference frames R|; unchanged across N/candidate pools",
                   ranges={str(n): dict(count=len(combinations[n]), O_min=float(stats[n]["O_mean"].min()),
                                        O_max=float(stats[n]["O_mean"].max()), C_min=float(stats[n]["C"].min()),
                                        C_max=float(stats[n]["C"].max())) for n in stats},
                   all_N=all_region, N4_8_16=primary_region,
                   E1_status=e1_status, E1_target=chosen_region["target"], E1_primary_N_values=chosen_ns,
                   contrasts=contrasts, tolerance_sensitivity=tolerance_sensitivity,
                   matched_sets=matched, search_seconds=timings,
                   decision_case="conditional_feasibility_found" if primary_region["max_min_count"] else "partial_or_not_found_in_finite_search",
                   limitations=["Examples share images and are not independent scene replicates.",
                                "Equal mean overlap and coverage do not fix baseline, rotation or visibility topology.",
                                "Unsuccessful finite search does not prove infeasibility.",
                                "This is a geometry feasibility pilot, not a reconstruction-quality or causal experiment.",
                                "Reference-surface metrics differ from the historical TUM observed-depth voxel metrics."])
    _write_json(folder/"summary.json", summary)
    _write_json(folder/"matched_view_sets.json", matched)
    return stats, summary
