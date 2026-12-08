"""Download selected original SceneFun3D assets; resumable, serial, auditable.

URLs and names follow the official SceneFun3D download_utils/download_data.py.
ZIP archives are retained; the experiment extracts only selected frames.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://cvg-data.inf.ethz.ch/scenefun3d/v1/train'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def emit(**record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def download(url, path):
    partial = path.with_name(path.name + '.part')
    if path.exists():
        emit(event='existing', asset=path.name, bytes=path.stat().st_size)
        return
    for attempt in range(1, 7):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {'User-Agent': 'SceneFun3D-E0-research/1.0'}
            if offset:
                headers['Range'] = f'bytes={offset}-'
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                append = offset > 0 and response.status == 206
                total_from_range = None
                if response.status == 206:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if not match or int(match.group(1)) != offset or int(match.group(2))+1 != int(match.group(3)):
                        raise OSError('Unexpected Content-Range; partial retained without appending')
                    total_from_range = int(match.group(3))
                if not append:
                    offset = 0
                remaining = int(response.headers.get('Content-Length', 0))
                expected = remaining + offset if remaining else None
                if total_from_range is not None:
                    if expected and expected != total_from_range:
                        raise OSError('Content-Length and Content-Range disagree')
                    expected = total_from_range
                if expected and shutil.disk_usage(path.parent).free < max(0, expected-offset) + 2*2**30:
                    raise RuntimeError('Insufficient free disk for this asset plus 2 GiB working space')
                emit(event='download_start', asset=path.name, expected_bytes=expected, resume_bytes=offset)
                last = time.monotonic()
                with partial.open('ab' if append else 'wb') as stream:
                    while True:
                        block = response.read(2**20)
                        if not block:
                            break
                        stream.write(block)
                        offset += len(block)
                        if time.monotonic()-last > 20:
                            emit(event='progress', asset=path.name, bytes=offset, expected_bytes=expected)
                            last = time.monotonic()
                if expected and offset != expected:
                    raise IOError(f'Incomplete body: {offset} / {expected}')
            if path.suffix == '.zip' and not zipfile.is_zipfile(partial):
                raise IOError('Response is not a valid ZIP archive')
            partial.replace(path)
            emit(event='download_complete', asset=path.name, bytes=path.stat().st_size)
            return
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise RuntimeError(f'Human access/authorization may be required for {url}: HTTP {error.code}') from error
            if error.code == 404:
                raise RuntimeError(f'Official asset not found: {url}') from error
            emit(event='retry', asset=path.name, attempt=attempt, error=str(error))
        except (OSError, TimeoutError) as error:
            emit(event='retry', asset=path.name, attempt=attempt, error=str(error))
        if attempt < 6:
            time.sleep(min(15*attempt, 60))
    raise RuntimeError(f'Download failed after retries: {url}; partial retained at {partial}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--visit', default='420673')
    parser.add_argument('--video', default='42445198')
    parser.add_argument('--assets', nargs='+', default=['crop_mask', 'hires_poses', 'hires_wide_intrinsics', 'laser_scan_5mm', 'hires_depth', 'hires_wide'])
    args = parser.parse_args()
    folder = ROOT/'data/scenefun3d'/args.visit
    video = folder/args.video
    video.mkdir(parents=True, exist_ok=True)
    names = {
        'crop_mask': (f'{args.visit}_crop_mask.npy', folder),
        'laser_scan_5mm': (f'{args.visit}_laser_scan.ply', folder),
        'annotations': (f'{args.visit}_annotations.json', folder),
        'descriptions': (f'{args.visit}_descriptions.json', folder),
        'motions': (f'{args.visit}_motions.json', folder),
        'hires_poses': ('hires_poses.traj', video),
        'estimated_transform': (f'{args.video}_estimated_transform.npy', video),
        'refined_transform': (f'{args.video}_refined_transform.npy', video),
        **{name:(f'{name}.zip', video) for name in ['hires_wide_intrinsics', 'hires_depth', 'hires_wide']},
    }
    manifest_path = folder/'download_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        'visit_id':args.visit, 'video_id':args.video, 'assets':{},
        'official_downloader':'https://github.com/SceneFun3D/scenefun3d/blob/main/data_downloader/download_utils/download_data.py',
        'license':'https://scenefun3d.github.io/documentation/license/',
        'scope':'One approved scene/video, six geometry/RGB assets only; ZIPs retained.'}
    for asset in args.assets:
        name, destination = names[asset]
        relative = name if destination == folder else f'{args.video}/{name}'
        url = f'{BASE}/{args.visit}/{relative}'
        path = destination/name
        download(url, path)
        previous = manifest['assets'].get(asset, {})
        sha = previous.get('sha256') if previous.get('bytes') == path.stat().st_size else None
        sha = sha or digest(path)
        manifest['assets'][asset] = {'url':url,'path':str(path.relative_to(ROOT)),
            'bytes':path.stat().st_size,'sha256':sha,'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    emit(event='all_requested_assets_ready', assets=list(manifest['assets']), manifest=str(manifest_path))


if __name__ == '__main__':
    main()
