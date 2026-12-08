"""Synthetic checks for SceneFun3D conventions; no dataset assets are required."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import zlib

import cv2
import numpy as np

from src.geometry import union_count
from src.scenefun_dataset import (
    frame_key,
    farthest_indices,
    pack_reference_visibility,
    prepare_frames,
    project_points,
    read_laser_scan,
    read_poses,
    surface_sample,
    surface_visibility,
    zip_index,
)


class SceneFunDatasetTests(unittest.TestCase):
    def _write_laser(self, root, points, mask, endian='<'):
        """Keep extra vertex fields and original point order in a binary PLY."""
        path = root/'laser.ply'
        fmt = 'binary_little_endian' if endian == '<' else 'binary_big_endian'
        vertices = np.zeros(len(points), dtype=np.dtype([
            ('x', endian+'f4'), ('y', endian+'f4'), ('z', endian+'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ]))
        for axis, name in enumerate(('x', 'y', 'z')):
            vertices[name] = np.asarray(points)[:, axis]
        vertices['red'] = np.arange(len(points))
        header = (f'ply\nformat {fmt} 1.0\nelement vertex {len(points)}\n'
                  'property float x\nproperty float y\nproperty float z\n'
                  'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                  'end_header\n').encode('ascii')
        path.write_bytes(header + vertices.tobytes())
        mask_path = root/'crop.npy'
        np.save(mask_path, mask)
        return path, mask_path

    def _make_frame_fixture(self, root, bad_depth=None, bad_rgb=None):
        """Build the minimum 16-frame pool, mixing landscape and portrait."""
        data = root/'scene'
        video = data/'video'
        video.mkdir(parents=True)
        output = root/'output'
        output.mkdir()
        config = dict(visit_id='scene', video_id='video',
                      reference_frame_count=16, max_candidate_count=16)
        names = ('hires_wide', 'hires_depth', 'hires_wide_intrinsics')
        poses = []
        with contextlib.ExitStack() as stack:
            archives = {name: stack.enter_context(zipfile.ZipFile(
                video/f'{name}.zip', 'w')) for name in names}
            for i in range(16):
                timestamp = f'{1000+i*.1:.3f}'
                width, height = (10, 8) if i % 2 == 0 else (8, 10)
                depth_shape = (7, 7) if i == bad_depth else (height, width)
                rgb_shape = (7, 7) if i == bad_rgb else (height, width)
                depth = np.full(depth_shape, 1000+i, dtype=np.uint16)
                rgb = np.full((*rgb_shape, 3), i, dtype=np.uint8)
                ok_depth, encoded_depth = cv2.imencode('.png', depth)
                ok_rgb, encoded_rgb = cv2.imencode('.jpg', rgb)
                self.assertTrue(ok_depth and ok_rgb)
                stem = f'video_{timestamp}'
                archives['hires_depth'].writestr(
                    f'hires_depth/{stem}.png', encoded_depth.tobytes())
                archives['hires_wide'].writestr(
                    f'hires_wide/{stem}.jpg', encoded_rgb.tobytes())
                archives['hires_wide_intrinsics'].writestr(
                    f'hires_wide_intrinsics/{stem}.pincam',
                    f'{width} {height} 2 3 {width/2} {height/2}\n')
                poses.append(f'{timestamp} 0 0 0 {i*.01:.4f} 0 0\n')
        (video/'hires_poses.traj').write_text(''.join(poses))
        manifest = {'assets': {name: {'sha256': hashlib.sha256(
            (video/f'{name}.zip').read_bytes()).hexdigest()} for name in names}}
        (data/'download_manifest.json').write_text(json.dumps(manifest))
        return data, config, output

    def _make_selected_fixture(self, root):
        data, config, output = self._make_frame_fixture(root)
        video = data/'video'
        config['max_candidate_count'] = 8
        poses_by_key = read_poses(video/'hires_poses.traj')
        reference_ids = sorted(poses_by_key, key=float)
        order = farthest_indices(np.asarray([poses_by_key[key] for key in reference_ids]), 8)
        candidate_ids = [reference_ids[index] for index in order]
        manifest = dict(schema_version=1, visit_id='scene', video_id='video', complete=True,
            reference_frame_ids=reference_ids, candidate_frame_ids=candidate_ids,
            candidate_reference_indices=order, exact_correspondence_count=16,
            pose_count=16, intrinsics_count=16, files=[], archives={},
            selection_input_hashes={name:hashlib.sha256((video/name).read_bytes()).hexdigest()
                for name in ('hires_poses.traj', 'hires_wide_intrinsics.zip')})
        remote_directory = video/'remote_zip_metadata'
        remote_directory.mkdir()
        for asset in ('hires_depth', 'hires_wide'):
            archive_path = video/f'{asset}.zip'
            archive_info = dict(source_url=f'https://example.invalid/{asset}.zip',
                total_bytes=archive_path.stat().st_size, entry_count=16, timestamp_count=16)
            entries = []
            with zipfile.ZipFile(archive_path) as archive:
                for info in archive.infolist():
                    key = frame_key(info.filename)
                    entry = dict(timestamp=key, member=info.filename, bytes=info.file_size,
                                 crc32=f'{info.CRC:08x}')
                    entries.append(entry)
                    if asset == 'hires_depth' or key in candidate_ids:
                        relative = Path('selected')/asset/Path(info.filename).name
                        path = video/relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        payload = archive.read(info)
                        path.write_bytes(payload)
                        manifest['files'].append(dict(asset=asset, timestamp=key, path=str(relative),
                            member=info.filename, bytes=len(payload), crc32=f'{info.CRC:08x}',
                            sha256=hashlib.sha256(payload).hexdigest()))
            manifest['archives'][asset] = archive_info
            (remote_directory/f'{asset}_archive_index.json').write_text(
                json.dumps(dict(**archive_info, entries=entries)))
            archive_path.unlink()
        (video/'selected_frames_manifest.json').write_text(json.dumps(manifest))
        return data, config, output, manifest

    def test_timestamp_keys_ignore_archive_prefix_and_normalize_precision(self):
        expected = '123.450000'
        for name in ('video_123.450.jpg', 'folder/video_123.45.png',
                     'hires_wide_intrinsics/video_123.450000.pincam'):
            with self.subTest(name=name):
                self.assertEqual(frame_key(name), expected)
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            frame_key('hires_depth/readme.txt')

    def test_zip_index_ignores_metadata_and_rejects_timestamp_collisions(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'frames.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('folder/', '')
                archive.writestr('__MACOSX/._video_1.0.jpg', '')
                archive.writestr('folder/.DS_Store', '')
                archive.writestr('folder/video_1.000.jpg', b'frame')
            self.assertEqual(zip_index(path), {'1.000000': 'folder/video_1.000.jpg'})
            with zipfile.ZipFile(path, 'a') as archive:
                archive.writestr('other/video_1.0.jpg', b'other')
            with self.assertRaisesRegex(ValueError, 'Duplicate timestamp'):
                zip_index(path)

    def test_rodrigues_is_radians_and_world_to_camera_is_inverted(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'hires_poses.traj'
            path.write_text(f'# comment\n\n12.5 0 0 {np.pi/2:.17g} 1 2 3\n')
            pose = read_poses(path)['12.500000']
        expected = np.array([[0, 1, 0, -2], [-1, 0, 0, 1],
                             [0, 0, 1, -3], [0, 0, 0, 1]], dtype=float)
        np.testing.assert_allclose(pose, expected, atol=1e-12)
        np.testing.assert_allclose(pose @ [1, 0, 2, 1], [-2, 0, -1, 1], atol=1e-12)

    def test_poses_reject_nonfinite_bad_length_and_duplicate_keys(self):
        rows = ('1 0 0 nan 0 0 0\n', '1 0 0 0 0 0\n',
                '1.0 0 0 0 0 0 0\n1.000 0 0 0 1 0 0\n')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'poses.traj'
            for text in rows:
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(ValueError):
                        read_poses(path)

    def test_binary_ply_crop_uses_original_order_before_finite_filter(self):
        points = np.array([[9, 9, 9], [3, 0, 0], [np.nan, 2, 3],
                           [1, 0, 0], [5, 5, 5]], dtype=np.float32)
        mask = np.array([False, True, True, True, False])
        for endian in ('<', '>'):
            with self.subTest(endian=endian), tempfile.TemporaryDirectory() as temp:
                path, crop = self._write_laser(Path(temp), points, mask, endian)
                actual, audit = read_laser_scan(path, crop)
                np.testing.assert_array_equal(actual, [[3, 0, 0], [1, 0, 0]])
                self.assertEqual(audit['original_vertices'], 5)
                self.assertEqual(audit['crop_kept'], 3)
                self.assertEqual(audit['finite_cropped_vertices'], 2)

    def test_crop_mask_requires_boolean_type_and_original_vertex_count(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for mask in (np.array([1, 0], dtype=np.uint8), np.array([True])):
                with self.subTest(mask=mask):
                    path, crop = self._write_laser(root, [[0, 0, 1], [1, 0, 1]], mask)
                    with self.assertRaisesRegex(ValueError, 'original vertex order'):
                        read_laser_scan(path, crop)

    def test_surface_sampling_preserves_measured_points_and_stable_ids(self):
        points = np.array([[.021, .001, .001], [.025, .001, .001],
                           [.001, .001, .001], [.002, .003, .001],
                           [.049, .001, .001]], dtype=np.float32)
        sampled, indices = surface_sample(points, .02, np.zeros(3))
        np.testing.assert_array_equal(indices, [0, 2, 4])
        np.testing.assert_array_equal(sampled, points[[0, 2, 4]])
        self.assertFalse(np.shares_memory(sampled, points))

    def test_project_points_respects_camera_pose_finite_positive_depth_and_border(self):
        pose = np.array([[0, 1, 0, -2], [-1, 0, 0, 1],
                         [0, 0, 1, -3], [0, 0, 0, 1]], dtype=float)
        camera_points = np.array([[0, 0, 1], [1, 1, 1], [-2, 0, 1],
                                  [0, 0, 0], [0, 0, -.2], [np.nan, 0, 1],
                                  [np.inf, 0, 1], [0, 0, .04]])
        with np.errstate(invalid='ignore'):
            world = camera_points @ pose[:3, :3].T + pose[:3, 3]
            ids, u, v, z = project_points(world, pose,
                dict(intrinsics=[2, 2, 5, 4], width=12, height=10))
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(u, [5, 7])
        np.testing.assert_array_equal(v, [4, 6])
        np.testing.assert_allclose(z, [1, 1])

    def test_visibility_uses_mm_depth_rejects_occlusion_and_reports_threshold_sensitivity(self):
        points = np.array([[0, 0, 1], [0, 0, 1.04], [0, 0, 1.01],
                           [1, 0, 1], [-5, 0, 5.04], [0, 0, 2],
                           [0, 0, -1], [np.nan, 0, 1]], dtype=float)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'depth.png'
            depth = np.zeros((10, 12), dtype=np.uint16)
            depth[4, 5] = 1000
            depth[4, 4] = 5000
            self.assertTrue(cv2.imwrite(str(path), depth))
            frame = dict(intrinsics=[1, 1, 5, 4], width=12, height=10,
                         depth_path=str(path))
            with contextlib.redirect_stdout(io.StringIO()), np.errstate(invalid='ignore'):
                visible, extra = surface_visibility(points, [frame], np.eye(4)[None],
                    abs_tol=.02, rel_tol=.01,
                    extra_thresholds={'tighter': (.005, .002), 'looser': (.05, .02)})
        np.testing.assert_array_equal(visible[0], [0, 2, 4])
        np.testing.assert_array_equal(extra['tighter'][0], [0])
        np.testing.assert_array_equal(extra['looser'][0], [0, 1, 2, 4])

    def test_visibility_uses_each_frames_intrinsics_and_dimensions(self):
        with tempfile.TemporaryDirectory() as temp:
            frames = []
            for i, (width, height, cx, cy) in enumerate(((12, 10, 5, 4), (10, 12, 4, 5))):
                depth = np.zeros((height, width), dtype=np.uint16)
                depth[cy, cx] = 2000
                path = Path(temp)/f'depth_{i}.png'
                self.assertTrue(cv2.imwrite(str(path), depth))
                frames.append(dict(intrinsics=[3, 4, cx, cy], width=width,
                                   height=height, depth_path=str(path)))
            with contextlib.redirect_stdout(io.StringIO()):
                visible, _ = surface_visibility(np.array([[0, 0, 2.]]), frames,
                                               np.repeat(np.eye(4)[None], 2, axis=0))
        for values in visible:
            np.testing.assert_array_equal(values, [0])

    def test_fixed_reference_denominator_is_reused_when_candidate_pool_changes(self):
        reference_sets = [np.array([0, 2]), np.array([1, 2]), np.array([3])]
        universe, reference_bits = pack_reference_visibility(reference_sets)
        denominator = len(universe)
        np.testing.assert_array_equal(universe, [0, 1, 2, 3])
        self.assertEqual(union_count([0], reference_bits)/denominator, .5)
        self.assertEqual(union_count([0, 1], reference_bits)/denominator, .75)
        self.assertEqual(union_count([0, 1, 2], reference_bits)/denominator, 1.)
        self.assertEqual(denominator, 4)
        with self.assertRaisesRegex(ValueError, 'No reference surface'):
            pack_reference_visibility([np.array([], dtype=np.int64)])

    def test_prepare_frames_retains_per_frame_k_and_mixed_orientation(self):
        with tempfile.TemporaryDirectory() as temp:
            data, config, output = self._make_frame_fixture(Path(temp))
            metadata, poses = prepare_frames(data, config, output)
            self.assertEqual(metadata['exact_correspondences'], 16)
            self.assertEqual(metadata['reference_frame_count'], 16)
            self.assertEqual(metadata['candidate_reference_indices'], list(range(16)))
            self.assertEqual(poses.shape, (16, 4, 4))
            for i, frame in enumerate(metadata['frames']):
                width, height = (10, 8) if i % 2 == 0 else (8, 10)
                self.assertEqual((frame['width'], frame['height']), (width, height))
                self.assertEqual(frame['intrinsics'], [2., 3., width/2, height/2])
                self.assertTrue(Path(frame['rgb_path']).is_file())
                self.assertEqual(len(frame['rgb_sha256']), 64)
                self.assertEqual(len(frame['depth_sha256']), 64)
                self.assertEqual(frame['pose_time_error_s'], 0.)
            np.testing.assert_allclose(poses[:, 0, 3], -np.arange(16)*.01)
            saved = json.loads((output/'candidate_metadata.json').read_text())
            self.assertEqual(saved['reference_frame_ids'], metadata['reference_frame_ids'])
            self.assertTrue((output/'camera_poses.npz').is_file())

    def test_prepare_frames_rejects_depth_or_rgb_dimensions_mismatching_that_frame(self):
        for field in ('bad_depth', 'bad_rgb'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                data, config, output = self._make_frame_fixture(Path(temp), **{field: 3})
                with self.assertRaisesRegex(ValueError, 'dimensions differ'):
                    prepare_frames(data, config, output)

    def test_selected_mode_uses_exact_fps_order_without_full_image_zips(self):
        with tempfile.TemporaryDirectory() as temp:
            data, config, output, selected = self._make_selected_fixture(Path(temp))
            metadata, poses = prepare_frames(data, config, output)
            self.assertEqual(metadata['download_mode'], 'selected_frames_manifest')
            self.assertEqual(metadata['reference_frame_count'], 16)
            self.assertEqual(len(metadata['frames']), 8)
            self.assertEqual(metadata['candidate_reference_indices'], selected['candidate_reference_indices'])
            self.assertEqual([frame['rgb_id'] for frame in metadata['frames']], selected['candidate_frame_ids'])
            self.assertEqual(poses.shape, (16, 4, 4))
            self.assertTrue(all(Path(frame['rgb_path']).is_file() for frame in metadata['frames']))
            # RGB is absent for noncandidate reference frames, and is never required.
            self.assertEqual(sum(Path(frame['rgb_path']).is_file() for frame in metadata['reference_frames']), 8)
            self.assertIn('selected_frames_manifest', metadata['source_hashes'])
            self.assertIn('hires_poses.traj', metadata['source_hashes'])
            self.assertIn('hires_wide_intrinsics.zip', metadata['source_hashes'])
            self.assertNotIn('hires_wide', metadata['source_hashes'])
            self.assertNotIn('hires_depth', metadata['source_hashes'])

    def test_selected_mode_rejects_same_length_content_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            data, config, output, selected = self._make_selected_fixture(Path(temp))
            path = data/'video'/selected['files'][0]['path']
            payload = bytearray(path.read_bytes())
            payload[-1] ^= 1
            path.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                prepare_frames(data, config, output)

    def test_selected_mode_rejects_configuration_and_selection_input_drift(self):
        for change in ('reference_count', 'candidate_count', 'candidate_order', 'pose'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                data, config, output, selected = self._make_selected_fixture(Path(temp))
                if change == 'reference_count':
                    config['reference_frame_count'] = 15
                elif change == 'candidate_count':
                    config['max_candidate_count'] = 7
                elif change == 'candidate_order':
                    selected['candidate_reference_indices'].reverse()
                    (data/'video/selected_frames_manifest.json').write_text(json.dumps(selected))
                else:
                    with (data/'video/hires_poses.traj').open('a') as stream:
                        stream.write('# changed input\n')
                with self.assertRaisesRegex(ValueError, 'selection/configuration|input SHA256'):
                    prepare_frames(data, config, output)

    def test_selected_mode_rejects_empty_depth_instead_of_reselecting(self):
        with tempfile.TemporaryDirectory() as temp:
            data, config, output, selected = self._make_selected_fixture(Path(temp))
            record = next(row for row in selected['files'] if row['asset'] == 'hires_depth')
            path = data/'video'/record['path']
            depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertTrue(cv2.imwrite(str(path), np.zeros_like(depth)))
            payload = path.read_bytes()
            record.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                          crc32=f'{zlib.crc32(payload) & 0xffffffff:08x}')
            index_path = data/'video/remote_zip_metadata/hires_depth_archive_index.json'
            index = json.loads(index_path.read_text())
            remote = next(row for row in index['entries'] if row['timestamp'] == record['timestamp'])
            remote.update(bytes=record['bytes'], crc32=record['crc32'])
            index_path.write_text(json.dumps(index))
            (data/'video/selected_frames_manifest.json').write_text(json.dumps(selected))
            with self.assertRaisesRegex(ValueError, 'Empty depth.*cannot silently reselect'):
                prepare_frames(data, config, output)

    def test_incomplete_selected_download_without_full_zips_is_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            data, config, output, selected = self._make_selected_fixture(Path(temp))
            selected['complete'] = False
            (data/'video/selected_frames_manifest.json').write_text(json.dumps(selected))
            with self.assertRaisesRegex(ValueError, 'download is not complete'):
                prepare_frames(data, config, output)


if __name__ == '__main__':
    unittest.main()
