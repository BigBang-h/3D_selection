"""SceneFun3D hires adapter, fixed-reference surface visibility, and geometry QA.

The trajectory stores world-to-camera Rodrigues extrinsics in metres. RGB is
already upright. Hires RGB/depth/K/poses share the Faro coordinate frame; the
Faro-to-ARKit transform is deliberately not applied. Depth PNG stores mm.
"""
import hashlib
import json
from pathlib import Path
import re
import time
import zipfile
import zlib

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .dataset import sha256, write_csv
from .geometry import backproject, pair_geometry, transform, pack_visibility


def frame_key(name):
    match = re.search(r'(\d+(?:\.\d+)?)$', Path(name).stem)
    if not match:
        raise ValueError(f'Cannot identify timestamp: {name}')
    return f'{float(match.group(1)):.6f}'


def zip_index(path):
    with zipfile.ZipFile(path) as archive:
        result = {}
        for name in archive.namelist():
            if name.endswith('/') or Path(name).name.startswith('.') or '__MACOSX' in name:
                continue
            key = frame_key(name)
            if key in result:
                raise ValueError(f'Duplicate timestamp in {path}: {key}')
            result[key] = name
        return result


def read_poses(path):
    poses = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        row = np.asarray(line.split(), dtype=float)
        if len(row) != 7 or not np.isfinite(row).all():
            raise ValueError(f'Invalid trajectory row: {line[:100]}')
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = Rotation.from_rotvec(row[1:4]).as_matrix()
        world_to_camera[:3, 3] = row[4:7]
        key = f'{row[0]:.6f}'
        if key in poses:
            raise ValueError(f'Duplicate trajectory timestamp: {key}')
        poses[key] = np.linalg.inv(world_to_camera)
    return poses


def farthest_indices(poses, count):
    """Deterministic position+orientation diversity; no arbitrary minimum baseline."""
    if count >= len(poses):
        return list(range(len(poses)))
    baseline, angle = pair_geometry(poses)
    scale = max(float(np.linalg.norm(np.ptp(poses[:, :3, 3], axis=0))), .1)
    distances = baseline/scale + angle/180
    selected = [int(np.argmax(distances.mean(axis=1)))]
    nearest = distances[selected[0]].copy()
    while len(selected) < count:
        nearest[selected] = -1
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(nearest, distances[index])
    return selected


def extract_member(archive, name, destination):
    """Extract one known archive member using its basename, avoiding archive paths."""
    path = destination/Path(name).name
    if not path.exists():
        destination.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(name))
    return path


def _prepare_selected_frames(data, config, output, manifest, manifest_sha256):
    """Validate and consume the exact reference/candidate selection already fetched.

    Image ZIPs are deliberately not required or assigned fictional hashes. The
    complete remote central directories reconstruct the original selection pool;
    local PNG/JPEG size, CRC and SHA verify only the actual selected members.
    """
    video = data/config['video_id']
    if (str(manifest.get('visit_id')) != str(config['visit_id'])
            or str(manifest.get('video_id')) != str(config['video_id'])):
        raise ValueError('Selected-frame manifest scene/video does not match configuration')
    if manifest.get('schema_version', 1) != 1:
        raise ValueError('Unsupported selected-frame manifest schema')
    poses_by_key = read_poses(video/'hires_poses.traj')
    intrinsics_index = zip_index(video/'hires_wide_intrinsics.zip')
    source_hashes = {'selected_frames_manifest': manifest_sha256}
    expected_inputs = manifest.get('selection_input_hashes', {})
    for name in ('hires_poses.traj', 'hires_wide_intrinsics.zip'):
        actual = sha256(video/name)
        if expected_inputs.get(name) != actual:
            raise ValueError(f'Selection input SHA256 mismatch or missing hash: {name}')
        source_hashes[name] = actual

    remote_indices = {}
    for asset in ('hires_wide', 'hires_depth'):
        index_path = video/'remote_zip_metadata'/f'{asset}_archive_index.json'
        if not index_path.is_file():
            raise ValueError(f'Missing remote archive index needed to verify frame selection: {index_path}')
        index = json.loads(index_path.read_text())
        archive = manifest.get('archives', {}).get(asset, {})
        for field in ('source_url', 'total_bytes', 'entry_count', 'timestamp_count'):
            if not archive.get(field) or archive[field] != index.get(field):
                raise ValueError(f'Remote archive metadata mismatch for {asset}: {field}')
        entries = index.get('entries', [])
        if len(entries) != archive['entry_count']:
            raise ValueError(f'Remote archive entry count differs for {asset}')
        by_key = {}
        for row in entries:
            if 'timestamp' not in row:
                continue
            key = f"{float(row['timestamp']):.6f}"
            if key in by_key or frame_key(row['member']) != key:
                raise ValueError(f'Duplicate or inconsistent remote timestamp for {asset}: {key}')
            by_key[key] = row
        if len(by_key) != archive['timestamp_count']:
            raise ValueError(f'Remote timestamp count differs for {asset}')
        remote_indices[asset] = by_key
        source_hashes[f'{asset}_remote_archive_index'] = sha256(index_path)

    common = sorted(set(poses_by_key).intersection(intrinsics_index,
        remote_indices['hires_wide'], remote_indices['hires_depth']), key=float)
    if len(common) < 16:
        raise ValueError(f'Only {len(common)} exactly corresponding RGB/depth/K/pose frames')
    for field, expected in (('exact_correspondence_count', len(common)),
                            ('pose_count', len(poses_by_key)),
                            ('intrinsics_count', len(intrinsics_index))):
        if manifest.get(field) != expected:
            raise ValueError(f'Selected-frame inventory count mismatch: {field}')
    expected_reference_indices = farthest_indices(np.asarray([poses_by_key[key] for key in common]),
        min(int(config['reference_frame_count']), len(common)))
    reference_ids = [common[index] for index in expected_reference_indices]
    if manifest.get('reference_frame_ids') != reference_ids:
        raise ValueError('Reference frame selection/configuration differs from completed download')
    poses = np.asarray([poses_by_key[key] for key in reference_ids])
    order = farthest_indices(poses, min(int(config['max_candidate_count']), len(poses)))
    candidate_ids = [reference_ids[index] for index in order]
    if (manifest.get('candidate_reference_indices') != order
            or manifest.get('candidate_frame_ids') != candidate_ids):
        raise ValueError('Candidate frame selection/configuration differs from completed download')

    local_files = {}
    expected_files = ({('hires_depth', key) for key in reference_ids}
                      | {('hires_wide', key) for key in candidate_ids})
    for row in manifest.get('files', []):
        asset, key = row.get('asset'), row.get('timestamp')
        identity = (asset, key)
        if identity not in expected_files or identity in local_files:
            raise ValueError(f'Unexpected or duplicate selected member: {identity}')
        remote = remote_indices[asset][key]
        if (row.get('member') != remote['member'] or row.get('bytes') != remote['bytes']
                or str(row.get('crc32')).lower() != str(remote['crc32']).lower()):
            raise ValueError(f'Selected member does not match remote archive index: {identity}')
        relative = Path(row.get('path', ''))
        expected_relative = Path('selected')/asset/Path(remote['member']).name
        path = video/relative
        if (relative != expected_relative or path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(video.resolve())):
            raise ValueError(f'Missing or unsafe selected member path: {identity}')
        if path.stat().st_size != row['bytes']:
            raise ValueError(f'Selected member byte size mismatch: {identity}')
        digest, crc = hashlib.sha256(), 0
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
                crc = zlib.crc32(block, crc)
        if digest.hexdigest() != row.get('sha256'):
            raise ValueError(f'Selected member SHA256 mismatch: {identity}')
        if f'{crc & 0xffffffff:08x}' != str(row['crc32']).lower():
            raise ValueError(f'Selected member CRC32 mismatch: {identity}')
        if frame_key(path.name) != key:
            raise ValueError(f'Selected member filename timestamp mismatch: {identity}')
        local_files[identity] = (path, row)
        source_hashes[str(relative)] = digest.hexdigest()
    if set(local_files) != expected_files:
        missing = sorted(expected_files-set(local_files))
        raise ValueError(f'Completed manifest is missing selected members: {missing[:3]}')

    frames, quality = [], []
    with zipfile.ZipFile(video/'hires_wide_intrinsics.zip') as cameras:
        for key in reference_ids:
            camera = np.fromstring(cameras.read(intrinsics_index[key]).decode(), sep=' ')
            if (len(camera) != 6 or not np.isfinite(camera).all() or np.any(camera[:4] <= 0)
                    or not np.all(camera[:2] == np.floor(camera[:2]))):
                raise ValueError(f'Bad .pincam: {key}')
            width, height = map(int, camera[:2])
            depth_path, depth_row = local_files['hires_depth', key]
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if (depth is None or depth.ndim != 2 or depth.dtype != np.uint16
                    or depth.shape != (height, width)):
                raise ValueError(f'Depth/intrinsics dimensions differ or depth is not uint16 at {key}: '
                                 f'{None if depth is None else depth.shape} vs {(height,width)}')
            valid_fraction = float(np.mean(depth > 0))
            if valid_fraction == 0:
                raise ValueError(f'Empty depth in selected frame {key}; cannot silently reselect frames '
                                 'because only the approved candidate RGB members were downloaded')
            rgb_member = remote_indices['hires_wide'][key]['member']
            frame = dict(rgb_id=key, timestamp=float(key), rgb_archive_member=rgb_member,
                rgb_path=str(video/'selected/hires_wide'/Path(rgb_member).name),
                depth_path=str(depth_path), depth_sha256=depth_row['sha256'],
                intrinsics=camera[2:].tolist(), width=width, height=height,
                valid_depth_fraction=valid_fraction, pose_time_error_s=0.0)
            if key in candidate_ids:
                color_path, color_row = local_files['hires_wide', key]
                color = cv2.imread(str(color_path))
                if color is None or color.shape[:2] != (height, width):
                    raise ValueError(f'RGB/depth/K dimensions differ: {key}')
                frame['rgb_sha256'] = color_row['sha256']
            frames.append(frame)
            quality.append(dict(frame_id=key, valid_depth_fraction=valid_fraction, width=width, height=height))

    # Hash only assets which actually exist locally. download_manifest records
    # may also describe a planned or interrupted full ZIP; those are not hashes
    # of complete local archives and must not enter provenance.
    download_manifest_path = data/'download_manifest.json'
    if download_manifest_path.is_file():
        source_hashes['download_manifest'] = sha256(download_manifest_path)
        download_manifest = json.loads(download_manifest_path.read_text())
        known_paths = {'laser_scan_5mm': data/f"{config['visit_id']}_laser_scan.ply",
                       'crop_mask': data/f"{config['visit_id']}_crop_mask.npy",
                       'hires_poses': video/'hires_poses.traj',
                       **{asset:video/f'{asset}.zip' for asset in
                          ('hires_wide_intrinsics', 'hires_wide', 'hires_depth')}}
        for asset, row in download_manifest.get('assets', {}).items():
            path = known_paths.get(asset)
            if path is None or not path.is_file():
                continue
            actual = sha256(path)
            if row.get('sha256') != actual:
                raise ValueError(f'Local original asset SHA256 differs from download manifest: {asset}')
            source_hashes[asset] = actual
    cache_key = hashlib.sha256(json.dumps(dict(config=config, source_hashes=source_hashes,
        adapter_sha256=sha256(Path(__file__))), sort_keys=True).encode()).hexdigest()
    metadata = dict(scene_id=config['visit_id'], video_id=config['video_id'], cache_key=cache_key,
        download_mode='selected_frames_manifest',
        selected_frames_manifest=str(video/'selected_frames_manifest.json'),
        selected_archive_sources=manifest['archives'],
        inventory_counts={'poses':len(poses_by_key), 'hires_wide_intrinsics':len(intrinsics_index),
                          **{asset:len(index) for asset,index in remote_indices.items()}},
        exact_correspondences=len(common), rejected_empty_depth=0,
        reference_frame_count=len(frames), candidate_reference_indices=order,
        reference_frames=frames, reference_frame_ids=reference_ids,
        frames=[frames[i] for i in order], source_hashes=source_hashes,
        coordinates='Faro world; inverse Rodrigues world-to-camera extrinsics; optical +Z forward; metre units; depth PNG /1000; no extra image rotation or ARKit transform',
        image_border_exclusion_px=2, min_projected_depth_m=.05,
        scope='Geometry-only pilot; exact selected-member timestamp correspondence; fixed reference pool shared by 32 and 64 candidates.')
    (output/'candidate_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    write_csv(output/'reference_frame_quality.csv', quality)
    write_csv(output/'candidate_frames.csv', [dict(candidate_index=i, **{k:v for k,v in frame.items() if k!='intrinsics'},
        fx=frame['intrinsics'][0],fy=frame['intrinsics'][1],cx=frame['intrinsics'][2],cy=frame['intrinsics'][3])
        for i,frame in enumerate(metadata['frames'])])
    np.savez_compressed(output/'camera_poses.npz', reference_poses=poses, candidate_poses=poses[order], candidate_reference_indices=order)
    return metadata, poses


def prepare_frames(data, config, output):
    video = data/config['video_id']
    selected_manifest_path = video/'selected_frames_manifest.json'
    if selected_manifest_path.is_file():
        selected_bytes = selected_manifest_path.read_bytes()
        selected_manifest = json.loads(selected_bytes)
        if selected_manifest.get('complete') is True:
            return _prepare_selected_frames(data, config, output, selected_manifest,
                hashlib.sha256(selected_bytes).hexdigest())
        if not all((video/f'{asset}.zip').is_file() for asset in
                   ('hires_wide', 'hires_depth', 'hires_wide_intrinsics')):
            raise ValueError('Selected-frame download is not complete; resume fetch_scenefun_frames.py before preparation')
    poses_by_key = read_poses(video/'hires_poses.traj')
    indices = {name:zip_index(video/f'{name}.zip') for name in
               ['hires_wide', 'hires_depth', 'hires_wide_intrinsics']}
    common = sorted(set(poses_by_key).intersection(*[set(x) for x in indices.values()]), key=float)
    if len(common) < 16:
        raise ValueError(f'Only {len(common)} exactly corresponding RGB/depth/K/pose frames')
    selected = farthest_indices(np.asarray([poses_by_key[k] for k in common]),
                                min(config['reference_frame_count'], len(common)))
    frames, poses, quality = [], [], []
    with zipfile.ZipFile(video/'hires_wide_intrinsics.zip') as cameras, \
         zipfile.ZipFile(video/'hires_depth.zip') as depths:
        for index in selected:
            key = common[index]
            camera = np.fromstring(cameras.read(indices['hires_wide_intrinsics'][key]).decode(), sep=' ')
            if len(camera) != 6 or not np.isfinite(camera).all():
                raise ValueError(f'Bad .pincam: {key}')
            width, height = map(int, camera[:2])
            depth_path = extract_member(depths, indices['hires_depth'][key], video/'selected/hires_depth')
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.ndim != 2 or depth.shape != (height, width):
                raise ValueError(f'Depth/intrinsics dimensions differ at {key}: {None if depth is None else depth.shape} vs {(height,width)}')
            valid_fraction = float(np.mean(depth > 0))
            quality.append(dict(frame_id=key, valid_depth_fraction=valid_fraction, width=width, height=height))
            if valid_fraction == 0:
                continue
            frames.append(dict(rgb_id=key, timestamp=float(key), rgb_archive_member=indices['hires_wide'][key],
                rgb_path=str(video/'selected/hires_wide'/Path(indices['hires_wide'][key]).name),
                depth_path=str(depth_path), intrinsics=camera[2:].tolist(), width=width, height=height,
                valid_depth_fraction=valid_fraction, pose_time_error_s=0.0))
            poses.append(poses_by_key[key])
    poses = np.asarray(poses)
    if len(poses) < 16:
        raise ValueError('Fewer than 16 reference frames with nonzero depth')
    order = farthest_indices(poses, min(config['max_candidate_count'], len(poses)))
    with zipfile.ZipFile(video/'hires_wide.zip') as colors:
        for index in order:
            frame = frames[index]
            path = extract_member(colors, frame['rgb_archive_member'], video/'selected/hires_wide')
            color = cv2.imread(str(path))
            if color is None or color.shape[:2] != (frame['height'], frame['width']):
                raise ValueError(f'RGB/depth/K dimensions differ: {frame["rgb_id"]}')
            frame['rgb_sha256'] = sha256(path)
            frame['depth_sha256'] = sha256(frame['depth_path'])
    manifest = json.loads((data/'download_manifest.json').read_text())
    source_hashes = {asset:row['sha256'] for asset,row in manifest['assets'].items()}
    key = hashlib.sha256(json.dumps(dict(config=config, source_hashes=source_hashes,
        adapter_sha256=sha256(Path(__file__))), sort_keys=True).encode()).hexdigest()
    metadata = dict(scene_id=config['visit_id'], video_id=config['video_id'], cache_key=key,
        download_mode='full_zip',
        inventory_counts={'poses':len(poses_by_key), **{k:len(v) for k,v in indices.items()}},
        exact_correspondences=len(common), rejected_empty_depth=len(selected)-len(frames),
        reference_frame_count=len(frames), candidate_reference_indices=order,
        reference_frames=frames, reference_frame_ids=[f['rgb_id'] for f in frames],
        frames=[frames[i] for i in order], source_hashes=source_hashes,
        coordinates='Faro world; inverse Rodrigues world-to-camera extrinsics; optical +Z forward; metre units; depth PNG /1000; no extra image rotation or ARKit transform',
        image_border_exclusion_px=2, min_projected_depth_m=.05,
        scope='Geometry-only pilot; RGB/depth/pose matched exactly by timestamp; fixed reference pool shared by 32 and 64 candidates.')
    (output/'candidate_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    write_csv(output/'reference_frame_quality.csv', quality)
    write_csv(output/'candidate_frames.csv', [dict(candidate_index=i, **{k:v for k,v in f.items() if k!='intrinsics'},
        fx=f['intrinsics'][0],fy=f['intrinsics'][1],cx=f['intrinsics'][2],cy=f['intrinsics'][3]) for i,f in enumerate(metadata['frames'])])
    np.savez_compressed(output/'camera_poses.npz', reference_poses=poses, candidate_poses=poses[order], candidate_reference_indices=order)
    return metadata, poses


def read_laser_scan(path, crop_path):
    types = {'char':'i1','int8':'i1','uchar':'u1','uint8':'u1','short':'i2','int16':'i2',
        'ushort':'u2','uint16':'u2','int':'i4','int32':'i4','uint':'u4','uint32':'u4',
        'float':'f4','float32':'f4','double':'f8','float64':'f8'}
    properties, count, active, fmt = [], None, False, None
    with path.open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('Invalid PLY header')
        while True:
            line = stream.readline()
            if not line:
                raise ValueError('Truncated PLY header')
            tokens = line.decode('ascii').split()
            if not tokens:
                continue
            if tokens[0]=='format': fmt=tokens[1]
            elif tokens[0]=='element':
                active=tokens[1]=='vertex'
                if active: count=int(tokens[2])
            elif tokens[0]=='property' and active:
                if tokens[1]=='list': raise ValueError('Unexpected list property on PLY vertices')
                properties.append((tokens[2], types[tokens[1]]))
            elif tokens[0]=='end_header':
                offset=stream.tell(); break
    if fmt not in ('binary_little_endian','binary_big_endian'):
        raise ValueError(f'Expected binary laser PLY, got {fmt}; preserve file for an explicit adapter')
    endian='<' if fmt=='binary_little_endian' else '>'
    vertices=np.memmap(path,dtype=np.dtype([(name,endian+kind) for name,kind in properties]),mode='r',offset=offset,shape=(count,))
    mask=np.load(crop_path,allow_pickle=False)
    if mask.dtype != np.bool_ or mask.size != count:
        raise ValueError(f'Crop mask must be boolean and match original vertex order: {mask.dtype}/{mask.shape}, {count}')
    keep=mask.reshape(-1)
    points=np.column_stack([vertices[name][keep] for name in ('x','y','z')]).astype(np.float32)
    finite=np.isfinite(points).all(axis=1)
    points=points[finite]
    return points,dict(original_vertices=count,crop_kept=int(keep.sum()),finite_cropped_vertices=len(points),ply_format=fmt)


def surface_sample(points, size, origin):
    coords=np.floor((points-origin)/size).astype(np.int64)
    _, index=np.unique(coords,axis=0,return_index=True)
    # Choose an actual measured surface point, not a centroid displaced off a surface.
    index.sort()
    return points[index].copy(), index


def project_points(points, pose, frame):
    camera=(points-pose[:3,3]) @ pose[:3,:3]
    valid=np.isfinite(camera).all(axis=1) & (camera[:,2]>.05)
    ids=np.flatnonzero(valid)
    camera=camera[ids]
    fx,fy,cx,cy=frame['intrinsics']
    u=np.rint(fx*camera[:,0]/camera[:,2]+cx).astype(np.int64)
    v=np.rint(fy*camera[:,1]/camera[:,2]+cy).astype(np.int64)
    inside=(u>=2)&(u<frame['width']-2)&(v>=2)&(v<frame['height']-2)
    return ids[inside],u[inside],v[inside],camera[inside,2]


def surface_visibility(points, frames, poses, abs_tol=.02, rel_tol=.01, extra_thresholds=None):
    result, extra = [], {label:[] for label in (extra_thresholds or {})}
    for i,(frame,pose) in enumerate(zip(frames,poses)):
        raw=cv2.imread(frame['depth_path'],cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim!=2 or raw.shape!=(frame['height'],frame['width']):
            raise ValueError(f"Missing or mismatched depth for {frame.get('rgb_id',frame['depth_path'])}")
        depth=raw.astype(np.float32)/1000
        ids,u,v,z=project_points(points,pose,frame)
        observed=depth[v,u]
        good=np.isfinite(observed)&(observed>0)
        residual=np.abs(z-observed)
        result.append(ids[good & (residual <= np.maximum(abs_tol,rel_tol*observed))])
        for label,(absolute,relative) in (extra_thresholds or {}).items():
            extra[label].append(ids[good & (residual <= np.maximum(absolute,relative*observed))])
        if i%16==0 or i==len(frames)-1:
            print(f'VISIBILITY frame={i+1}/{len(frames)} surface_points={len(points)} visible={len(result[-1])}',flush=True)
    return result,extra


def pack_reference_visibility(sets):
    universe,bits=pack_visibility(sets)
    if not len(universe):
        raise ValueError('No reference surface points visible; inspect geometry before search')
    return universe,bits


def geometry_audit(points, metadata, poses, output):
    """A consistency check using shared Faro geometry, never independent GT accuracy."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tree=cKDTree(points)
    ids=np.unique(np.linspace(0,len(metadata['frames'])-1,min(12,len(metadata['frames'])),dtype=int))
    candidate_poses=poses[metadata['candidate_reference_indices']]
    rows=[]
    fig,axes=plt.subplots(3,4,figsize=(16,11),layout='constrained')
    for ax,index in zip(axes.flat,ids):
        frame=metadata['frames'][int(index)]
        pose=candidate_poses[index]
        depth=cv2.imread(frame['depth_path'],cv2.IMREAD_UNCHANGED).astype(np.float32)/1000
        world=transform(backproject(depth,frame['intrinsics'],stride=12),pose)
        distances,_=tree.query(world,k=1,workers=4)
        projected,u,v,z=project_points(points,pose,frame)
        observed=depth[v,u]
        valid=observed>0
        residual=np.abs(observed-z)
        near=valid & (residual<=np.maximum(.02,.01*observed))
        rows.append(dict(candidate_index=int(index),frame_id=frame['rgb_id'],width=frame['width'],height=frame['height'],
            valid_depth_fraction=float(np.mean(depth>0)),depth_points_checked=len(world),
            depth_to_reference_median_m=float(np.median(distances)),depth_to_reference_p90_m=float(np.quantile(distances,.9)),
            depth_to_reference_within_5cm=float(np.mean(distances<=.05)),
            in_frustum_reference_points=len(projected),depth_compatible_reference_points=int(near.sum()),
            within_5cm_includes_faro_mesh_holes=True))
        rgb=cv2.cvtColor(cv2.imread(frame['rgb_path']),cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        keep=np.flatnonzero(near)[::max(1,int(near.sum())//1500)]
        ax.scatter(u[keep],v[keep],s=1,c=z[keep],cmap='turbo',alpha=.55,rasterized=True)
        ax.set_title(f"c{index} | t={frame['rgb_id']}\nmedian depth-to-Faro: {np.median(distances)*100:.1f} cm",fontsize=9)
        ax.axis('off')
    for ax in list(axes.flat)[len(ids):]:ax.axis('off')
    fig.suptitle('SceneFun3D geometry consistency: RGB + depth-compatible Faro projections\nShared Faro source; this is an adapter check, not independent accuracy evaluation',fontsize=13)
    fig.savefig(output/'geometry_projection_audit.png',dpi=145)
    plt.close(fig)
    rotations=candidate_poses[:,:3,:3]
    audit=dict(status='shared_Faro_geometry_consistency_only',frames_checked=len(rows),rows=rows,
        median_depth_to_reference_m=float(np.median([r['depth_to_reference_median_m'] for r in rows])),
        median_fraction_depth_to_reference_within_5cm=float(np.median([r['depth_to_reference_within_5cm'] for r in rows])),
        max_rotation_orthogonality_error=float(np.max(np.abs(rotations.transpose(0,2,1)@rotations-np.eye(3)))),
        note='Depth is rendered from Faro mesh, reference is Faro scan. Nearest surface distances include mesh filling, scan sampling and alignment. No independent ground truth claim.')
    (output/'geometry_validation.json').write_text(json.dumps(audit,indent=2)+'\n')
    write_csv(output/'geometry_validation_frames.csv',rows)
    # Only stop for a gross inconsistency likely to be a units/pose adapter error.
    if audit['median_depth_to_reference_m']>.5:
        raise RuntimeError('Gross geometry inconsistency (>0.5m median); stop and inspect projection audit')
    return audit
