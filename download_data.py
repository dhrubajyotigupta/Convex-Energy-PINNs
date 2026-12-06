"""Retrieve the archived numerical data without running any solvers."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import zipfile
import zlib

REPO = Path(__file__).resolve().parent
RECORD_ID = 24887899
DOI = '10.5281/zenodo.24887899'
ARCHIVES = (
    'Manuscript_Data.zip', 'FEM_Thermal.zip', 'FEM_Mechanics.zip',
    'Thermal_Vanilla.zip', 'Thermal_Energy.zip', 'Mechanics_Vanilla.zip',
    'Mechanics_Energy.zip', 'MCR_Refinement.zip',
)
CACHE = REPO / '_local_runs' / 'zenodo'
BASE_URL = f'https://zenodo.org/records/{RECORD_ID}/files/'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8388608), b''):
            h.update(block)
    return h.hexdigest()


def _fetch(name, destination, local_dir=None):
    temporary = destination.with_name(destination.name + '.part')
    try:
        if local_dir is not None:
            source = Path(local_dir) / name
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copyfile(source, temporary)
        else:
            request = Request(BASE_URL + name + '?download=1', headers={
                'User-Agent': 'Convex-Energy-PINNs/1.0'})
            try:
                with urlopen(request, timeout=120) as response, temporary.open('wb') as f:
                    shutil.copyfileobj(response, f, length=8388608)
            except HTTPError as exc:
                if exc.code in (401, 403, 404):
                    raise RuntimeError(f'Cannot access Zenodo record {RECORD_ID}. '
                                       'If it is still a draft, use --local-dir.') from exc
                raise
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _checksums(path):
    checks = {}
    for line in path.read_text(encoding='ascii').splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        if (name not in ARCHIVES or name in checks or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest.lower())):
            raise ValueError(f'Invalid checksum entry: {line}')
        checks[name] = digest.lower()
    if set(checks) != set(ARCHIVES):
        raise ValueError('Checksum manifest does not contain all eight archives.')
    return checks


def _member_matches(path, metadata):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != metadata['size']:
        return False
    crc = 0
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8388608), b''):
            crc = zlib.crc32(block, crc)
    return crc == metadata['crc32']


def _extract(archive, destination, digest):
    # Each archive has its own extraction root; no archive can overwrite another.
    marker = destination / '.archive.json'
    with zipfile.ZipFile(archive) as z:
        files = {}
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if (p.is_absolute() or '..' in p.parts or '\\' in info.filename
                    or ':' in info.filename or not p.parts
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError(f'Unsafe ZIP member: {info.filename}')
            if info.is_dir():
                continue
            if str(p) in files or str(p) == '.archive.json':
                raise ValueError(f'Duplicate or reserved ZIP member: {p}')
            files[str(p)] = {'size': info.file_size, 'crc32': info.CRC}
        expected = {'sha256': digest, 'files': files}
        if marker.is_file():
            try:
                previous = json.loads(marker.read_text())
                if previous == expected and all(
                    _member_matches(destination / name, metadata)
                    for name, metadata in files.items()
                ):
                    return destination
            except (OSError, ValueError):
                pass
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / 'data'
            staged.mkdir()
            for info in z.infolist():
                if info.is_dir():
                    continue
                path = staged.joinpath(*PurePosixPath(info.filename).parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as source, path.open('wb') as target:
                    shutil.copyfileobj(source, target, length=8388608)
            (staged / '.archive.json').write_text(json.dumps(expected), encoding='ascii')
            if destination.exists():
                shutil.rmtree(destination)
            staged.replace(destination)
    return destination


def download_data(archives=('Manuscript_Data.zip',), local_dir=None):
    """Return extraction directories for the selected archives.

    The default retrieves only Manuscript_Data.zip and the small checksum file.
    Pass local_dir to test against a local copy of the unpublished dataset.
    """
    if isinstance(archives, str):
        archives = (archives,)
    archives = tuple(dict.fromkeys(archives))
    if not archives or any(name not in ARCHIVES for name in archives):
        raise ValueError(f'Choose from {ARCHIVES}')
    if local_dir is None:
        local_dir = os.environ.get('ZENODO_LOCAL_DIR') or None
    if local_dir is not None:
        local_dir = Path(local_dir).expanduser().resolve()
    downloads = CACHE / 'archives'
    extracted = CACHE / 'data'
    downloads.mkdir(parents=True, exist_ok=True)
    extracted.mkdir(parents=True, exist_ok=True)
    manifest = downloads / 'SHA256SUMS.txt'
    # Refresh the tiny manifest so a corrected draft cache cannot mask the release.
    _fetch(manifest.name, manifest, local_dir)
    checks = _checksums(manifest)
    result = {}
    for name in archives:
        path = downloads / name
        digest = checks[name]
        if not path.is_file() or sha256(path) != digest:
            print(f'Retrieving {name}...', flush=True)
            _fetch(name, path, local_dir)
        if sha256(path) != digest:
            path.unlink(missing_ok=True)
            raise RuntimeError(f'SHA-256 verification failed: {name}')
        result[name] = _extract(path, extracted / path.stem, digest)
        print(f'PASS: {name}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='*', choices=ARCHIVES, metavar='ARCHIVE')
    parser.add_argument('--local-dir', type=Path, help='Use verified local archives instead of Zenodo')
    parser.add_argument('--all', action='store_true', help='Retrieve all eight archives (about 13 GB)')
    args = parser.parse_args()
    names = ARCHIVES if args.all else args.archives or (ARCHIVES[0],)
    for name, path in download_data(names, args.local_dir).items():
        print(f'{name}: {path}')


if __name__ == '__main__':
    main()
