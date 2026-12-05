"""Read-only archive inventory and safe extraction; never trains or evaluates models."""
import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    destination = args.destination.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    manifest = {'archive': str(args.archive.resolve()),
                'archive_bytes': args.archive.stat().st_size,
                'archive_sha256': sha256(args.archive), 'members': []}
    print('Archive SHA-256: ' + manifest['archive_sha256'], flush=True)
    with zipfile.ZipFile(args.archive) as archive:
        for entry in archive.infolist():
            target = (destination / entry.filename).resolve()
            target.relative_to(destination)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                raise FileExistsError('Refusing to overwrite: ' + str(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            with archive.open(entry) as source, target.open('xb') as sink:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                    sink.write(block)
                    digest.update(block)
                    size += len(block)
            if size != entry.file_size:
                raise ValueError('Length mismatch: ' + entry.filename)
            manifest['members'].append({'member': entry.filename, 'bytes': size,
                'compressed_bytes': entry.compress_size, 'crc32': f'{entry.CRC:08x}',
                'sha256': digest.hexdigest(), 'crc_verified': True,
                'path': str(target)})
            args.output.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            print(f'{entry.filename}: {size} bytes, CRC OK, SHA {digest.hexdigest()}', flush=True)
    manifest['elapsed_seconds'] = round(time.time() - start, 3)
    manifest['complete'] = True
    args.output.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Extraction complete', flush=True)


if __name__ == '__main__':
    main()
