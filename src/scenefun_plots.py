"""Static scientific figures for the SceneFun3D reference-surface pilot.

Candidate cameras and selected cameras are intentionally drawn in separate figures.
In a selected-set panel, every camera marker belongs to that set; labels are zero-
based candidate indices, not additional cameras. Surface points are grey dots.
"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


COLORS = {2: "#4477AA", 4: "#EE6677", 8: "#228833", 16: "#AA3377"}
LEVEL_ORDER = {"low": 0, "mid": 1, "middle": 1, "high": 2}


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.name


def _sample_surface(points, maximum=18000):
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return np.empty((0, 3))
    points = points[:, :3]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) > maximum:
        indices = np.linspace(0, len(points) - 1, maximum, dtype=int)
        points = points[indices]
    return points


def _bounds(surface, poses):
    centers = poses[:, :3, 3]
    all_points = np.vstack((surface, centers)) if len(surface) else centers
    lower = all_points.min(axis=0)
    upper = all_points.max(axis=0)
    span = np.maximum(upper - lower, .2)
    margin = np.maximum(span * .07, .08)
    return lower - margin, upper + margin


def _axes3d(ax, bounds):
    lower, upper = bounds
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
           zlim=(lower[2], upper[2]), xlabel="World X (m)",
           ylabel="World Y (m)", zlabel="World Z (m)")
    ax.set_box_aspect(upper - lower)
    ax.view_init(elev=27, azim=-59)
    ax.tick_params(labelsize=7)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_fontsize(8)


def _axes_xy(ax, bounds):
    lower, upper = bounds
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
           xlabel="World X (m)", ylabel="World Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=7)
    ax.grid(alpha=.16)


def _camera_color(index, total):
    return plt.cm.turbo((index + .5) / max(total, 1))


def _draw_cameras(ax, indices, poses, bounds, three_d=True, labels=True):
    indices = np.asarray(indices, dtype=int)
    lower, upper = bounds
    arrow_length = float(np.linalg.norm(upper - lower)) * .035
    label_offsets = ((5, 5), (5, -10), (-14, 5), (12, 5), (-14, -10),
                     (0, 12), (12, -3), (-12, -3), (4, 15), (-15, 13),
                     (5, -15), (-15, -15))
    for ordinal, index in enumerate(indices):
        center = poses[index, :3, 3]
        direction = poses[index, :3, 2]
        direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        direction = direction * arrow_length
        color = _camera_color(index, len(poses))
        if three_d:
            ax.scatter(*center, marker="s", s=45, color=color,
                       edgecolors="black", linewidths=.65, depthshade=False,
                       zorder=5)
            ax.quiver(*center, *direction, color=color, linewidth=1,
                      arrow_length_ratio=.28)
            if labels:
                ax.text(*(center + arrow_length * .12), f"{index}",
                        fontsize=7, color="black", zorder=6)
        else:
            ax.scatter(*center[:2], marker="s", s=44, color=color,
                       edgecolors="black", linewidths=.65, zorder=5)
            ax.annotate("", xy=center[:2] + direction[:2], xytext=center[:2],
                        arrowprops=dict(arrowstyle="->", color=color, lw=1))
            if labels:
                ax.annotate(str(index), xy=center[:2],
                            xytext=label_offsets[ordinal % len(label_offsets)],
                            textcoords="offset points", fontsize=7, zorder=6)


def _representatives(summary, experiment):
    records = [r for r in summary.get("matched_sets", [])
               if r.get("experiment_id") == experiment]
    groups = {}
    for record in records:
        key = (record.get("level", f"N{record['N']}")
               if experiment != "E1" else f"N{record['N']}")
        if key not in groups:
            groups[key] = record
    if experiment == "E1":
        return sorted(groups.items(), key=lambda item: int(item[1]["N"]))
    return sorted(groups.items(), key=lambda item: (
        LEVEL_ORDER.get(str(item[0]).lower(), 99),
        float(item[1]["O_mean"] if experiment == "E2" else item[1]["C"])))


def _plot_oc(folder, stats, summary, config):
    fig, ax = plt.subplots(figsize=(9, 6.2))
    for n, result in sorted(stats.items()):
        step = max(1, len(result["C"]) // 10000)
        ax.scatter(result["O_mean"][::step], result["C"][::step],
                   s=4, alpha=.16, color=COLORS.get(int(n), "#555555"),
                   rasterized=True, label=f"N={n}; {len(result['C']):,} sets searched")
    region = summary.get("N4_8_16", {}) or {}
    actual_target = summary.get("E1_target", region.get("target"))
    if actual_target is not None:
        x, y = actual_target
        eo, ec = config["epsilon_O"], config["epsilon_C"]
        rect = Rectangle((x-eo, y-ec), 2*eo, 2*ec, fill=False,
                         edgecolor="black", linewidth=1.2, linestyle="--",
                         label=f"E1 selected window; N={summary.get('E1_primary_N_values', [4,8,16])}")
        ax.add_patch(rect)
    marker = {"E1": "s", "E2": "^", "E3": "D"}
    edge = {"E1": "black", "E2": "#d66000", "E3": "#542788"}
    for experiment in ("E1", "E2", "E3"):
        selected = [r for _, r in _representatives(summary, experiment)]
        if selected:
            ax.scatter([r["O_mean"] for r in selected], [r["C"] for r in selected],
                       marker=marker[experiment], s=62, facecolors="none",
                       edgecolors=edge[experiment], linewidths=1.5, zorder=5,
                       label=f"Selected {experiment} representatives")
    ax.set(xlabel="Mean pairwise reference-surface IoU, O",
           ylabel="Coverage of fixed reference-visible surface, C",
           title="SceneFun3D: observed O-C combinations\n"
                 "Finite search; a common window does not imply causal isolation")
    ax.grid(alpha=.2)
    ax.legend(loc="best", fontsize=7.5, markerscale=1.7)
    fig.tight_layout()
    return _save(fig, folder / "oc_feasible.png")


def _plot_candidates(folder, surface, poses, bounds):
    fig = plt.figure(figsize=(12, 5.4))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    if len(surface):
        ax3.scatter(*surface.T, s=.35, color="#777777", alpha=.13,
                    linewidths=0, rasterized=True)
        ax2.scatter(*surface[:, :2].T, s=.35, color="#888888", alpha=.1,
                    linewidths=0, rasterized=True)
    indices = np.arange(len(poses))
    _draw_cameras(ax3, indices, poses, bounds, labels=len(poses) <= 40)
    _draw_cameras(ax2, indices, poses, bounds, three_d=False,
                  labels=len(poses) <= 40)
    _axes3d(ax3, bounds)
    _axes_xy(ax2, bounds)
    ax3.set_title("All candidate cameras: 3D", fontsize=11)
    ax2.set_title("Same cameras: XY projection", fontsize=11)
    fig.suptitle(f"Candidate inventory only: {len(poses)} square camera markers\n"
                 "Grey dots = Faro reference; short arrows = camera optical axes",
                 fontsize=12)
    fig.tight_layout(rect=(0, .02, 1, .89))
    return _save(fig, folder / "candidate_cameras.png")


def _plot_selected(folder, experiment, representatives, surface, poses, bounds):
    if not representatives:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.text(.5, .55, f"{experiment}: no matched set found", ha="center",
                va="center", fontsize=15)
        ax.text(.5, .32, "Under this candidate pool, tolerances and finite search budget.\n"
                "This does not establish that a feasible set is impossible.",
                ha="center", va="center", fontsize=10)
        return _save(fig, folder / f"{experiment}_selected_cameras.png")
    count = len(representatives)
    fig = plt.figure(figsize=(5*count, 9))
    for column, (level, record) in enumerate(representatives):
        indices = list(map(int, record["candidate_indices"]))
        if len(indices) != int(record["N"]) or len(set(indices)) != len(indices):
            raise ValueError(f"Camera count mismatch in {experiment} {level}")
        ax3 = fig.add_subplot(2, count, column+1, projection="3d")
        ax2 = fig.add_subplot(2, count, count+column+1)
        if len(surface):
            ax3.scatter(*surface.T, s=.3, color="#777777", alpha=.1,
                        linewidths=0, rasterized=True)
            ax2.scatter(*surface[:, :2].T, s=.3, color="#888888", alpha=.08,
                        linewidths=0, rasterized=True)
        # Candidate IDs remain in the XY panel, where they can be staggered.
        _draw_cameras(ax3, indices, poses, bounds, labels=False)
        _draw_cameras(ax2, indices, poses, bounds, three_d=False)
        _axes3d(ax3, bounds)
        _axes_xy(ax2, bounds)
        ax3.set_title(f"{level}: exactly {len(indices)} selected cameras\n"
                      f"N={record['N']}   O={record['O_mean']:.4f}   C={record['C']:.4f}",
                      fontsize=10)
        label_text = ", ".join(map(str, indices))
        ax2.set_title("Same selected cameras: XY projection", fontsize=10)
        ax2.text(.5, -.19, f"Candidate IDs: {label_text}",
                 transform=ax2.transAxes, ha="center", va="top", fontsize=7,
                 wrap=True)
    descriptions = {
        "E1": "Vary N; approximately match O and C",
        "E2": "Vary O; N=8 and approximately matched C",
        "E3": "Vary C; N=8 and approximately matched O",
    }
    fig.suptitle(f"{experiment}: {descriptions[experiment]}\n"
                 "Squares = selected camera centers only; grey dots = reference surface. "
                 "Labels = candidate IDs.", fontsize=12)
    fig.subplots_adjust(left=.025, right=.98, top=.87, bottom=.09,
                        wspace=.25, hspace=.35)
    return _save(fig, folder / f"{experiment}_selected_cameras.png")


def _frame_image(frame, metadata):
    value = frame.get("rgb_path")
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute() and metadata.get("data_root"):
        path = Path(metadata["data_root"]) / path
    image = cv2.imread(str(path))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image is not None else None


def _plot_rgb(folder, experiment, level, record, metadata):
    indices = list(map(int, record["candidate_indices"]))
    columns = min(4, len(indices))
    rows = int(np.ceil(len(indices)/columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns*3.3, rows*3.1),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, indices):
        frame = metadata["frames"][index]
        im = _frame_image(frame, metadata)
        if im is not None:
            step = max(1, int(max(im.shape[:2])/700))
            ax.imshow(im[::step, ::step])
        else:
            ax.text(.5, .5, "RGB unavailable", ha="center", va="center")
        frame_id = str(frame.get("rgb_id", frame.get("frame_id", index)))
        # Frame identifiers stay complete, with wrapping rather than truncation.
        label = "\n".join(frame_id[i:i+36] for i in range(0, len(frame_id), 36))
        ax.set_title(f"Candidate {index} | frame {label}", fontsize=7.5, pad=4)
    fig.suptitle(f"{experiment} {level}: exactly {len(indices)} selected RGB frames\n"
                 f"N={record['N']}   O={record['O_mean']:.4f}   C={record['C']:.4f}",
                 fontsize=12)
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.88,
                        wspace=.08, hspace=.36)
    safe_level = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(level))
    return _save(fig, folder / f"{experiment}_{safe_level}_rgb.png")


def plot_case(folder, stats, summary, metadata, surface_points, poses, config):
    """Write one case's plots and return their filenames relative to ``folder``.

    Every selected-set figure uses the same world bounds and camera coloring as
    the separate candidate inventory. Plotting never modifies set statistics.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses):
        raise ValueError("Expected a nonempty candidate camera-to-world array")
    if len(metadata.get("frames", [])) != len(poses):
        raise ValueError("Frame inventory and candidate pose counts differ")
    surface = _sample_surface(surface_points)
    bounds = _bounds(surface, poses)
    paths = [_plot_oc(folder, stats, summary, config),
             _plot_candidates(folder, surface, poses, bounds)]
    for experiment in ("E1", "E2", "E3"):
        representatives = _representatives(summary, experiment)
        paths.append(_plot_selected(folder, experiment, representatives,
                                    surface, poses, bounds))
        for level, record in representatives:
            paths.append(_plot_rgb(folder, experiment, level, record, metadata))
    return paths
