"""Fetch public research assets; never redistribute the downloaded vendor files.

Data: Oxford VGG affine covariant regions benchmark.
Model: Magic Leap SuperPointPretrainedNetwork, noncommercial research license.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.cache'
DATA = ROOT / 'data'
SCENES = ['bark', 'bikes', 'boat', 'graf', 'leuven', 'trees', 'ubc', 'wall']
BASE = 'https://www.robots.ox.ac.uk/~vgg/research/affine/det_eval_files/'


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size == 0:
        req = urllib.request.Request(url, headers={'User-Agent': 'CourseResearch/1.0'})
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()
        temporary = target.with_suffix(target.suffix + '.partial')
        temporary.write_bytes(data)
        temporary.replace(target)
    data = target.read_bytes()
    print(target.name, len(data), flush=True)
    return {'url': url, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def main():
    CACHE.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    manifest_path = ROOT / 'asset_manifest.json'
    manifest = json.loads(manifest_path.read_text('utf-8')) if manifest_path.exists() else {}
    commit = manifest.get('superpoint_commit')
    if not commit:
        req = urllib.request.Request(
            'https://api.github.com/repos/magicleap/SuperPointPretrainedNetwork/commits/master',
            headers={'User-Agent': 'CourseResearch/1.0'})
        with urllib.request.urlopen(req, timeout=30) as response:
            commit = json.load(response)['sha']
    manifest['superpoint_commit'] = commit
    manifest.setdefault('downloaded_utc', datetime.now(timezone.utc).isoformat())
    assets = manifest.setdefault('assets', {})
    for name in ['demo_superpoint.py', 'superpoint_v1.pth', 'LICENSE']:
        url = f'https://raw.githubusercontent.com/magicleap/SuperPointPretrainedNetwork/{commit}/{name}'
        assets[name] = download(url, CACHE / name)
    # Preserve original vendor file. Make the legacy grid_sample convention explicit
    # and load tensor-only weights with PyTorch's restricted deserializer.
    source = (CACHE / 'demo_superpoint.py').read_text('utf-8')
    source = source.replace('torch.load(weights_path)', 'torch.load(weights_path, weights_only=True)')
    source = source.replace('torch.load(weights_path,\n', 'torch.load(weights_path, weights_only=True,\n')
    source = source.replace('grid_sample(coarse_desc, samp_pts)',
                            'grid_sample(coarse_desc, samp_pts, align_corners=True)')
    (CACHE / 'superpoint_compat.py').write_text(source, encoding='utf-8')
    manifest['compatibility_edits'] = ['torch.load weights_only=True', 'grid_sample align_corners=True (legacy convention)']
    manifest['compatibility_sha256'] = hashlib.sha256(source.encode()).hexdigest()
    assets['DataREADME'] = download(BASE + 'DataREADME', CACHE / 'DataREADME')
    for scene in SCENES:
        archive = CACHE / f'{scene}.tar.gz'
        assets[scene] = download(BASE + f'{scene}.tar.gz', archive)
        destination = DATA / scene
        destination.mkdir(exist_ok=True)
        # Only extract known regular image / homography files, without archive paths.
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar.getmembers():
                name = Path(member.name).name
                if not member.isfile() or not (name.endswith(('.ppm', '.pgm')) or name.startswith('H1to')):
                    continue
                with tar.extractfile(member) as incoming, (destination / name).open('wb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
        assert all(any((destination / f'img{i}.{ext}').exists() for ext in ['ppm', 'pgm'])
                   for i in range(1, 7)), scene
        assert len(list(destination.glob('H1to*'))) >= 5, scene
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Ready: 8 scenes, 48 images, 40 reference-target pairs.', flush=True)


if __name__ == '__main__':
    main()
