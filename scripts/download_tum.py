"""Download only configured TUM archives; resume partial files and verify gzip/tar."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]


def ranged_download(url, partial, offset, total, label):
    """Bounded parallel range requests; reuse an existing contiguous prefix."""
    chunk_size=16*1024*1024
    if offset==0:
        partial.write_bytes(b'')
    chunks=[(start,min(start+chunk_size,total)-1) for start in range(offset,total,chunk_size)]
    def fetch(bounds):
        start,end=bounds
        path=partial.with_name(partial.name+f'.range-{start}-{end}')
        if path.exists() and path.stat().st_size==end-start+1:
            return path
        for attempt in range(5):
            try:
                req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(req,timeout=60) as response:
                    expected=f'bytes {start}-{end}/{total}'
                    if response.status!=206 or response.headers.get('Content-Range')!=expected:
                        raise RuntimeError('Server did not honor the requested range')
                    with path.open('wb') as stream:
                        shutil.copyfileobj(response,stream,length=1024*1024)
                if path.stat().st_size!=end-start+1:
                    raise RuntimeError('Incomplete range')
                return path
            except Exception:
                if attempt==4:raise
                time.sleep(2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(fetch,b):b for b in chunks}
        completed=offset
        for future in concurrent.futures.as_completed(futures):
            path=future.result();completed+=path.stat().st_size
            print(f'{label}: parallel verified {completed/1e6:.1f}/{total/1e6:.1f} MB',flush=True)
    with partial.open('ab') as stream:
        for start,end in chunks:
            path=partial.with_name(partial.name+f'.range-{start}-{end}')
            with path.open('rb') as source:shutil.copyfileobj(source,stream)
            # Keep range files until assembly is fully written, so interruption can resume.
    if partial.stat().st_size!=total:raise RuntimeError('Assembled archive has wrong length')
    for start,end in chunks:
        partial.with_name(partial.name+f'.range-{start}-{end}').unlink()


def download(scene, data_root):
    folder = ROOT / 'downloads' / 'tum'
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (scene['id'] + '.tgz')
    partial = archive.with_suffix('.tgz.part')
    dest = data_root / scene['id']
    marker = dest / '.e0_download_complete.json'
    if marker.exists():
        print(f"{scene['id']}: already verified/extracted", flush=True)
        return json.loads(marker.read_text())
    start = time.monotonic()
    if not archive.exists():
        for attempt in range(5):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                req = urllib.request.Request(scene['source'], headers={'Range': f'bytes={offset}-'} if offset else {})
                with urllib.request.urlopen(req, timeout=60) as response:
                    resume = offset > 0 and response.status == 206
                    if not resume:
                        offset = 0
                    total = int(response.headers.get('Content-Length', 0)) + offset
                    if total and shutil.disk_usage(data_root).free < total * 3:
                        raise RuntimeError('Insufficient free disk for archive and extracted data')
                    print(f"{scene['id']}: total={total/1e6:.1f} MB, resume={offset/1e6:.1f} MB", flush=True)
                    if total-offset>128*1024*1024:
                        final_url=response.url
                        response.close()
                        ranged_download(final_url,partial,offset,total,scene['id'])
                        done=total
                    else:
                        last = time.monotonic()
                        done = offset
                        with partial.open('ab' if resume else 'wb') as stream:
                            while chunk := response.read(1024 * 1024):
                                stream.write(chunk)
                                done += len(chunk)
                                if time.monotonic() - last > 20:
                                    print(f"{scene['id']}: {done/1e6:.1f}/{total/1e6:.1f} MB", flush=True)
                                    last = time.monotonic()
                    if total and done != total:
                        raise RuntimeError(f'Incomplete response: {done}/{total}')
                os.replace(partial, archive)
                break
            except Exception as exc:
                print(f"{scene['id']}: attempt {attempt+1}: {exc}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(2)
    digest = hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest()
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()  # Also reads/decompresses the full archive.
        for member in members:
            target = (data_root / member.name).resolve()
            if not target.is_relative_to(data_root.resolve()) or member.issym() or member.islnk():
                raise RuntimeError(f'Unsafe archive member: {member.name}')
        tar.extractall(data_root, members=members, filter='data')
    record = dict(scene_id=scene['id'], url=scene['source'], archive_bytes=archive.stat().st_size,
                  archive_sha256=digest, archive_integrity='gzip/tar parsed successfully; no upstream checksum verified',
                  extracted_files=sum(m.isfile() for m in members),
                  extracted_bytes=sum(m.size for m in members if m.isfile()), seconds=time.monotonic()-start)
    marker.write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'configs/tum_pilot.yaml'))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    data_root = ROOT / config['data_root']
    data_root.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        records = list(executor.map(lambda scene: download(scene, data_root), config['scenes']))
    (data_root / 'download_manifest.json').write_text(json.dumps(records, indent=2))
