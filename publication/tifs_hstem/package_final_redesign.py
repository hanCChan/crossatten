"""Publish review artifacts and portable figure sources without running models."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import tempfile
import zipfile
import pymupdf as fitz
from build_tables import HERE, read_inputs

OUT = HERE / 'output/final_redesign'
DELIVERY = Path('D:/crossatten/outputs')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def metadata():
    data, origins = read_inputs()
    assert origins == json.loads((HERE / 'EVIDENCE_SOURCES.json').read_text(encoding='utf-8'))
    folder = HERE / 'figure_data'
    write(folder / 'frozen_plot_inputs.json', dict(values=data, origins=origins))
    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'matplotlib', 'pillow', 'pymupdf')}
    write(folder / 'software_versions.json', versions)
    files = {p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(folder.iterdir())
             if p.is_file() and p.name != 'FIGURE_DATA_PROVENANCE.json'}
    write(folder / 'FIGURE_DATA_PROVENANCE.json', dict(
        frozen_origins=origins, files=files, date='2026-11-30',
        confusion_provenance='confusion_native.json: all raw prediction hashes, alignment checks, counts',
        pca_provenance='pca_packets_provenance.json: fixed fold 0 seed 201, original coordinates and feature hashes',
        new_training=0, new_model_inference=0, new_target_iq_reads=0,
        protocols='Native, Strict-IB and matched GPU results remain distinct; repeated fits are not independent acquisitions',
        units='accuracy: percent; differences: percentage points; latency: milliseconds; throughput: packets/second; parameters: count'))
    path = HERE / 'approved_figures.json'
    registry = json.loads(path.read_text(encoding='utf-8'))
    for stem, row in registry['figures'].items():
        if not row.get('allow_regeneration', True):
            from figure_policy import can_generate
            assert can_generate(stem) is False
            continue
        for ext in ('svg', 'pdf'):
            row[ext]['sha256'] = sha(HERE / row[ext]['path'])
    write(path, registry)
    # Exercise the actual overwrite guard against temporary artwork, without
    # changing the author's pending approval state in the real registry.
    import figure_policy
    original = figure_policy.HERE
    try:
        with tempfile.TemporaryDirectory(prefix='hstem_guard_') as tmp:
            folder = Path(tmp); figure_policy.HERE = folder
            assert folder.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
            row = {'author_approval': 'confirmed', 'allow_regeneration': False}
            for ext in ('svg', 'pdf'):
                p = folder / ('approved.' + ext); p.write_bytes(b'approved artwork')
                row[ext] = dict(path=p.name, sha256=sha(p))
            write(folder / 'approved_figures.json', dict(figures={'approved': row}))
            assert figure_policy.can_generate('approved') is False
            (folder / 'approved.svg').write_bytes(b'changed artwork')
            try:
                figure_policy.can_generate('approved')
            except ValueError as error:
                assert 'hash mismatch' in str(error)
            else:
                raise AssertionError('Modified approved artwork was accepted')
    finally:
        figure_policy.HERE = original
    write(OUT / 'approval_guard_check.json', dict(confirmed_artwork_skipped=True, modified_artwork_rejected=True,
                                                production_registry_unchanged=True))
    print('Portable frozen inputs, provenance, artwork hashes and overwrite guard verified.')


def package():
    DELIVERY.mkdir(exist_ok=True)
    for source, name in [(HERE / 'output/pdf/hstem_tifs_manuscript.pdf', 'HStem_TIFS_Redesigned.pdf'),
                         (OUT / 'figure_comparison.pdf', 'HStem_Figure_Comparison.pdf'),
                         (OUT / 'architecture_options.pdf', 'HStem_Architecture_Options.pdf'),
                         (HERE / 'FIGURE_FINAL_REVIEW.zh-CN.md', 'FIGURE_FINAL_REVIEW.zh-CN.md')]:
        shutil.copy2(source, DELIVERY / name)
    alternatives = OUT / 'architecture_options'; alternatives.mkdir(exist_ok=True)
    for tag, source in [('A', HERE / 'figures/identification_pipeline'),
                        ('B', HERE / 'output/figure_review/alternatives/identification_pipeline')]:
        for ext in ('svg', 'pdf'):
            shutil.copy2(source.with_suffix('.' + ext), alternatives / (tag + '.' + ext))
        doc = fitz.open(source.with_suffix('.pdf'))
        doc[0].get_pixmap(dpi=600).save(alternatives / (tag + '_600dpi.png'))
        doc.close()
    selected = list(HERE.glob('*.py')) + list(HERE.glob('*.json'))
    selected += [HERE / name for name in ('main.tex', 'supplement.tex', 'algorithm_hstem.tex',
                 'references.bib', 'FIGURE_FINAL_REVIEW.zh-CN.md')]
    selected += list((HERE / 'tables').glob('*.tex')) + list((HERE / 'figure_data').glob('*'))
    selected += [p for p in (HERE / 'figures').iterdir() if p.suffix in ('.svg', '.pdf')]
    selected += [HERE / 'output/pdf' / name for name in ('hstem_tifs_manuscript.pdf', 'hstem_tifs_supplement.pdf')]
    for subdir in ('600dpi', 'previews', 'architecture_options'):
        selected += list((OUT / subdir).iterdir())
    selected += [p for p in OUT.iterdir() if p.is_file() and p.suffix in ('.pdf', '.json', '.jpg')]
    selected += list((OUT / 'before').rglob('*'))
    selected += [HERE / '.gitattributes']
    paths = sorted({p for p in selected if p.is_file()})
    archive = DELIVERY / 'HStem_TIFS_Figures_Redesigned.zip'
    manifest = {p.relative_to(HERE).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size) for p in paths}
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in paths:
            z.write(p, p.relative_to(HERE).as_posix())
        z.writestr('DELIVERY_MANIFEST.json', json.dumps(manifest, indent=2))
        z.writestr('README_DELIVERY.txt', 'Formal figures: figures/*.svg and *.pdf\n'
                    '600 dpi previews and comparisons: output/final_redesign/\n'
                    'Portable redraw (no Git or private NPZ required):\n'
                    '  python export_vector.py --alternatives\n  python build_figures.py\n'
                    'Dependencies: Python, NumPy, Matplotlib and Inkscape; versions in figure_data/software_versions.json.\n'
                    'Original prediction exporters require registered local frozen evidence; do not rerun training.\n'
                    'For direct Overleaf upload use the separate HStem_TIFS_Overleaf.zip.\n')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(name)).hexdigest() == row['sha256'] for name, row in manifest.items())
    (DELIVERY / (archive.name + '.sha256')).write_text(sha(archive) + '  ' + archive.name + '\n', encoding='ascii')
    print(f'{archive}: {archive.stat().st_size / 2**20:.2f} MiB; {len(paths)} verified files')


def verify_portable():
    with tempfile.TemporaryDirectory(prefix='hstem_portable_') as tmp:
        folder = Path(tmp)
        assert folder.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
        for pattern in ('*.py', '*.json'):
            for p in HERE.glob(pattern):
                shutil.copy2(p, folder / p.name)
        for name in ('figure_data', 'figures'):
            shutil.copytree(HERE / name, folder / name)
        checks = []
        for command in (['python', 'build_figures.py'], ['python', 'export_vector.py']):
            result = subprocess.run(command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert result.returncode == 0, result.stdout.decode(errors='replace')
        manifest = json.loads((HERE / 'figure_manifest.json').read_text())['figures']
        for row in manifest:
            name = row['stem'] + '.pdf'
            original = fitz.open(HERE / 'figures' / name)
            rebuilt = fitz.open(folder / 'figures' / name)
            a, b = original[0].get_pixmap(dpi=120), rebuilt[0].get_pixmap(dpi=120)
            assert (a.width, a.height, a.samples) == (b.width, b.height, b.samples), name
            checks.append(name)
            original.close(); rebuilt.close()
        write(OUT / 'portable_redraw_check.json', dict(all_nine_figures_pixel_identical_at_120_dpi=True,
              git_checkout_required=False, private_npz_required=False, figures=checks))
    print('All nine figures reproduced outside the Git checkout, without private prediction files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--verify-portable', action='store_true')
    args = parser.parse_args()
    metadata()
    if args.verify_portable:
        verify_portable()
    if not args.metadata_only:
        package()
