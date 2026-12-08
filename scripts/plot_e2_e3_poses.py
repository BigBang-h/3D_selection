"""Plot the selected E2/E3 camera pose examples with square camera markers."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'matching_explanation'
OUT.mkdir(exist_ok=True)
RECORDS = json.loads((ROOT / 'outputs/matched_view_sets.json').read_text())
SCENES = [
    'rgbd_dataset_freiburg1_desk',
    'rgbd_dataset_freiburg3_long_office_household',
]
LEVEL_COLORS = ['#2878B5', '#E07A24', '#27936A']
LEVEL_NAMES = ['Low', 'Middle', 'High']


def set_equal_3d(ax, centers):
    mins = centers.min(axis=0)
    maxs = centers.max(axis=0)
    center = (mins + maxs) / 2
    radius = max(float((maxs - mins).max()) / 2, .1)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=26, azim=-58)


def main():
    for scene in SCENES:
        base = ROOT / 'outputs/tum_expanded64' / scene
        metadata = json.loads((base / 'candidate_metadata.json').read_text())
        with np.load(base / 'candidates.npz') as data:
            poses = data['poses']
        centers = poses[:, :3, 3]
        # TUM poses use the camera optical axis +Z.
        forward = np.einsum('nij,j->ni', poses[:, :3, :3], np.array([0., 0., 1.]))
        scene_extent = np.ptp(centers, axis=0)
        arrow_len = max(float(np.linalg.norm(scene_extent)) * .045, .09)

        for exp in ('E2', 'E3'):
            summary = json.loads((base / 'voxel_0.020/summary.json').read_text())['contrasts'][exp]
            fixed = summary['fixed_variable']
            fixed_target = summary['fixed_target']
            fixed_eps = summary['fixed_tolerance']
            varied = summary['varied_variable']
            fig = plt.figure(figsize=(17, 6.6))
            for level_i, level in enumerate(summary['levels']):
                ax = fig.add_subplot(1, 3, level_i + 1, projection='3d')
                # Keep one representative set per level: exactly eight selected cameras.
                candidates = [next(r for r in RECORDS if r['scene_id'] == scene
                                   and r['candidate_pool'] == 'expanded64'
                                   and r['experiment_id'] == exp
                                   and r['combination_index'] == combo_idx)
                              for combo_idx in level['selected_indices']]
                target_xy = ([level['target'], fixed_target]
                             if varied == 'O_mean' else [fixed_target, level['target']])
                def match_error(record):
                    return (((record['O_mean'] - target_xy[0]) / .02) ** 2
                            + ((record['C'] - target_xy[1]) / .03) ** 2)
                record = min(candidates, key=match_error)
                ids = np.asarray(record['candidate_indices'], dtype=int)
                if len(ids) != 8:
                    raise ValueError(f"Expected 8 selected cameras, got {len(ids)} for {scene} {exp}")
                p, d = centers[ids], forward[ids] * arrow_len
                ax.scatter(*p.T, marker='s', s=52, c=LEVEL_COLORS[level_i],
                           edgecolors='white', linewidths=.55, depthshade=False)
                ax.quiver(p[:, 0], p[:, 1], p[:, 2], d[:, 0], d[:, 1], d[:, 2],
                          color=LEVEL_COLORS[level_i], length=1, normalize=False,
                          linewidth=1.1, arrow_length_ratio=.24)
                set_equal_3d(ax, centers)
                target = level['target']
                ax.set_title(f"{LEVEL_NAMES[level_i]} {varied.replace('_mean','')} target={target:.3f}\n"
                             f"1 representative example × 8 cameras", fontsize=11, pad=9)
                ax.set_xlabel('World X (m)', labelpad=1)
                ax.set_ylabel('World Y (m)', labelpad=1)
                ax.set_zlabel('World Z (m)', labelpad=1)
                ax.tick_params(labelsize=7, pad=0)
                ax.grid(alpha=.18)
            var_label = 'O (mean pairwise voxel IoU)' if varied == 'O_mean' else 'C (coverage)'
            fixed_label = 'C (coverage)' if fixed == 'C' else 'O (mean pairwise voxel IoU)'
            fig.suptitle(f"{scene.replace('rgbd_dataset_', '')} · {exp}: vary {var_label}, "
                         f"hold {fixed_label} near {fixed_target:.3f} ± {fixed_eps:.2f}\n"
                         "Each panel: one representative set of 8 cameras · arrows: optical axis",
                         fontsize=13, y=1.02)
            fig.subplots_adjust(left=.01, right=.99, top=.82, bottom=.02, wspace=.02)
            path = OUT / f'{scene.replace("rgbd_dataset_", "")}_{exp.lower()}_poses.png'
            fig.savefig(path, dpi=190, bbox_inches='tight')
            plt.close(fig)
            print(path)


if __name__ == '__main__':
    main()
