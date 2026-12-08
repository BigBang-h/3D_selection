import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .geometry import backproject, transform, pair_geometry


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_list(path):
    return [line.split() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_depth(path, config):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError(f'Expected uint16 depth PNG: {path}')
    z = raw.astype(np.float32)/config['depth_scale']
    valid = (z >= config['depth_range_m'][0]) & (z <= config['depth_range_m'][1])
    # Remove depth discontinuities rather than merging across object boundaries.
    jump = config['edge_depth_jump_m']
    horizontal = (np.abs(np.diff(z, axis=1)) > jump)
    vertical = (np.abs(np.diff(z, axis=0)) > jump)
    valid[:, 1:] &= ~horizontal
    valid[:, :-1] &= ~horizontal
    valid[1:] &= ~vertical
    valid[:-1] &= ~vertical
    return np.where(valid, z, 0)


def prepare_scene(root, scene, config, output):
    data = root / config['data_root'] / scene['id']
    fingerprint = dict(rgb=sha256(data/'rgb.txt'), depth=sha256(data/'depth.txt'),
                       groundtruth=sha256(data/'groundtruth.txt'),
                       archive=json.loads((data/'.e0_download_complete.json').read_text())['archive_sha256'])
    implementation = {p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}
    key = hashlib.sha256(json.dumps(dict(scene=scene, config=config, fingerprint=fingerprint,
                                        implementation=implementation), sort_keys=True).encode()).hexdigest()
    cache = output/'candidates.npz'
    metadata_path = output/'candidate_metadata.json'
    if cache.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata['cache_key'] == key:
            with np.load(cache) as saved:
                points = [saved[f'points_{i}'] for i in range(len(metadata['frames']))]
                poses = saved['poses']
            return metadata, points, poses

    rgb = read_list(data/'rgb.txt')
    depth = read_list(data/'depth.txt')
    gt = np.asarray(read_list(data/'groundtruth.txt'), dtype=float)
    gt = gt[np.argsort(gt[:, 0])]
    if not np.isfinite(gt).all() or np.any(np.diff(gt[:, 0]) <= 0):
        raise ValueError('Invalid/nonmonotonic groundtruth trajectory')
    rt = np.array([float(x[0]) for x in rgb])
    dt = np.array([float(x[0]) for x in depth])
    # Greedy timestamp association, unique RGB and depth frames, nearest pairs first.
    possible = []
    for i, t in enumerate(rt):
        j = np.searchsorted(dt, t)
        for k in (j-1, j):
            if 0 <= k < len(dt) and abs(t-dt[k]) <= config['max_rgb_depth_dt']:
                possible.append((abs(t-dt[k]), i, k))
    used_rgb, used_depth, associated = set(), set(), []
    for delta, i, j in sorted(possible):
        if i not in used_rgb and j not in used_depth:
            associated.append((i, j, delta))
            used_rgb.add(i)
            used_depth.add(j)
    associated.sort()
    slerp = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))
    pool, poses, quality = [], [], []
    rejected_pose = 0
    for order, (i, j, delta) in enumerate(associated):
        t = rt[i]
        bracket = np.searchsorted(gt[:, 0], t)
        if bracket == 0 or bracket == len(gt) or gt[bracket, 0]-gt[bracket-1, 0] > config['max_pose_bracket']:
            rejected_pose += 1
            continue
        if order % config['candidate_pool_stride']:
            continue
        pose = np.eye(4)
        pose[:3, :3] = slerp([t]).as_matrix()[0]
        pose[:3, 3] = [np.interp(t, gt[:, 0], gt[:, k]) for k in (1, 2, 3)]
        z = load_depth(data/depth[j][1], config)
        valid_fraction = np.count_nonzero(z)/z.size
        row = dict(rgb_id=rgb[i][0], depth_id=depth[j][0], rgb_path=rgb[i][1], depth_path=depth[j][1],
                   rgb_timestamp=t, depth_timestamp=dt[j], rgb_depth_dt=delta,
                   valid_depth_fraction=valid_fraction, selected=False)
        quality.append(row)
        if valid_fraction < config['min_valid_depth_fraction']:
            continue
        pool.append(row)
        poses.append(pose)
    poses = np.asarray(poses)
    if len(pool) < config['candidate_count']:
        raise ValueError(f"Only {len(pool)} valid frames in {scene['id']}")
    baseline, angle = pair_geometry(poses)
    scale = max(np.linalg.norm(np.ptp(poses[:, :3, 3], axis=0)), 0.1)
    distance = baseline/scale + angle/180
    # Deterministic farthest point selection in position + orientation space.
    first = int(np.argmax(distance.mean(axis=1)))
    selected = [first]
    nearest = distance[first].copy()
    nearest[first] = -1
    while len(selected) < config['candidate_count']:
        duplicate = ((baseline[:, selected] < 0.03) & (angle[:, selected] < 3)).any(axis=1)
        scores = np.where(duplicate, -1, nearest)
        index = int(np.argmax(scores))
        if scores[index] < 0:
            raise ValueError('Insufficient distinct positions/orientations; review candidate pool')
        selected.append(index)
        nearest = np.minimum(nearest, distance[index])
        nearest[selected] = -1
    selected.sort(key=lambda i: pool[i]['rgb_timestamp'])
    frames, points = [], []
    for k, index in enumerate(selected):
        row = pool[index]
        row['selected'] = True
        row['candidate_index'] = k
        row['rgb_sha256'] = sha256(data/row['rgb_path'])
        row['depth_sha256'] = sha256(data/row['depth_path'])
        frames.append(row)
        points.append(transform(backproject(load_depth(data/row['depth_path'], config), scene['intrinsics'],
                                            config['pixel_stride']), poses[index]).astype(np.float32))
    selected_poses = poses[selected]
    origin = np.floor(np.min(np.concatenate(points), axis=0)/0.05)*0.05
    metadata = dict(scene_id=scene['id'], cache_key=key, fingerprint=fingerprint,
                    rgb_frames=len(rgb), depth_frames=len(depth), gt_poses=len(gt),
                    associated_frames=len(associated), pose_rejected_frames=rejected_pose,
                    valid_pool_frames=len(pool), inspected_pool_frames=len(quality),
                    frames=frames, origin=origin.tolist(),
                    scene_diagonal_m=float(np.linalg.norm(np.ptp(np.concatenate(points), axis=0))),
                    coordinate_note='TUM optical-camera-to-mocap-world; pose translation interpolated and quaternion SLERP at RGB timestamp; matched depth assumed registered at RGB time.')
    # Normalize audit rows, since selected frame dictionaries gained provenance fields.
    columns = sorted(set().union(*(r.keys() for r in quality)))
    write_csv(output/'frame_quality.csv', [{k:r.get(k, '') for k in columns} for r in quality])
    write_csv(output/'candidate_frames.csv', frames)
    write_csv(output/'all_frame_associations.csv', [dict(rgb_id=rgb[i][0], depth_id=depth[j][0], delta_seconds=d) for i,j,d in associated])
    np.savez_compressed(cache, poses=selected_poses, **{f'points_{i}':p for i,p in enumerate(points)})
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return metadata, points, selected_poses


def validate_geometry(root, scene, config, metadata, points, poses, output):
    data = root/config['data_root']/scene['id']
    baseline, angle = pair_geometry(poses)
    rows = []
    fx, fy, cx, cy = scene['intrinsics']
    for i in range(len(points)):
        score = baseline[i] + angle[i]/90
        score[i] = np.inf
        j = int(np.argmin(score))
        world = points[i][::4]
        p = (world-poses[j, :3, 3]) @ poses[j, :3, :3]
        positive = p[:, 2] > 0.1
        p = p[positive]
        u = np.rint(fx*p[:, 0]/p[:, 2]+cx).astype(int)
        v = np.rint(fy*p[:, 1]/p[:, 2]+cy).astype(int)
        target = load_depth(data/metadata['frames'][j]['depth_path'], config)
        inside = (u >= 0) & (u < target.shape[1]) & (v >= 0) & (v < target.shape[0])
        observed = target[v[inside], u[inside]]
        projected = p[inside, 2]
        valid = observed > 0
        residual = projected[valid]-observed[valid]
        # Full residual includes occlusion/disocclusion and is not calibration error alone.
        mutually_compatible = np.abs(residual) < 0.15
        rows.append(dict(source=i, target=j, baseline_m=float(baseline[i,j]), rotation_deg=float(angle[i,j]),
                         compared_pixels=len(residual), in_image_fraction=float(inside.mean()) if len(inside) else 0,
                         fraction_within_2cm=float(np.mean(np.abs(residual)<0.02)) if len(residual) else 0,
                         fraction_within_5cm=float(np.mean(np.abs(residual)<0.05)) if len(residual) else 0,
                         absolute_residual_median_m=float(np.median(np.abs(residual))) if len(residual) else None,
                         compatible_residual_median_m=float(np.median(np.abs(residual[mutually_compatible]))) if mutually_compatible.any() else None))
    write_csv(output/'reprojection_checks.csv', rows)
    finite = np.array([r['absolute_residual_median_m'] for r in rows if r['absolute_residual_median_m'] is not None])
    check = dict(pairs=len(rows), median_pair_absolute_residual_m=float(np.median(finite)),
                 median_pair_fraction_within_5cm=float(np.median([r['fraction_within_5cm'] for r in rows])),
                 max_rotation_orthogonality_error=float(np.max(np.abs(poses[:, :3, :3].transpose(0,2,1)@poses[:, :3, :3]-np.eye(3)))),
                 status='exploratory_reference_depth_only',
                 note='Occlusion and different observations contribute to residuals; no independent surface GT is available.')
    if len(finite) < len(points)//2 or np.median(finite) > 0.30:
        raise RuntimeError(f'Geometry check failed: {check}')
    (output/'geometry_validation.json').write_text(json.dumps(check, indent=2))
    return check
