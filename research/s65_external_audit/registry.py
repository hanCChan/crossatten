"""Paper-family identity is explicit; method display names never determine counts."""
from audit_common import *
import subprocess

PAPERS = [
    ('shen_tmc2024', 'shen_tmc2024', 'Shen receiver-agnostic LoRa', '', 'https://github.com/gxhen/receiverAgnosticRFFI', ROOT/'24-lora-external-audit/_upstream/gxhen/receiverAgnosticRFFI'),
    ('ma_tifs2025', 'ma_siamese', 'Toward Channel-Robust and Receiver-Independent Radio Frequency Fingerprint Identification', '10.1109/TIFS.2025.3630316', '', None),
    ('ibrff_tifs2026', 'ibrff', 'Information Bottleneck-Driven Cross-Receiver RF Fingerprinting for Physical-Layer Security', '10.1109/TIFS.2026.3723081', 'https://github.com/BeechburgPieStar/IB-RFF', EXEC/'upstream/IB-RFF'),
    ('asknet_lcomm2026', 'asknet', 'ASKNet: Adaptive Spectral Koopman Network for Cross-Domain Radio Frequency Fingerprinting', '10.1109/LCOMM.2026.3718894', 'https://github.com/BeechburgPieStar/ASKNet-RFF', EXEC/'upstream/ASKNet-RFF'),
    ('wavemlp_2026', 'wavemlp', 'WaveMLP: Cross-Receiver-Day RF Fingerprinting with Learnable Complex Wavelets', '10.1109/IMNS67862.2026.11655284', 'https://github.com/BeechburgPieStar/WaveMLP-RFF', ROOT/'external/WaveMLP-RFF'),
    ('shen_tifs2022', 'shen_tifs22_triplet', 'Towards Scalable and Channel-Robust Radio Frequency Fingerprint Identification for LoRa', '10.1109/TIFS.2022.3152404', 'https://github.com/gxhen/LoRa_RFFI', Path('D:/crossatten/.execution-s65/references/lora_official')),
    ('shen_tifs2023', 'shen_length_versatile', 'Towards Length-Versatile and Noise-Robust Radio Frequency Fingerprint Identification', '10.1109/TIFS.2023.3266626', 'https://github.com/gxhen/lengthVersatileRFFI', Path('D:/crossatten/.execution-s65/references/length_official')),
    ('shen_tifs2024_federated', 'federated_contrastive', 'Federated Radio Frequency Fingerprint Identification Powered by Unsupervised Contrastive Learning', '10.1109/TIFS.2024.3469820', 'https://github.com/gxhen/federatedRFFI', EXEC/'upstream/federatedRFFI'),
    ('cai_tifs2025_asa', 'asa', 'Toward Robust Radio Frequency Fingerprint Identification via Adaptive Semantic Augmentation', '10.1109/TIFS.2024.3522758', 'https://github.com/Edith-xx/Cross-Domain-RFFI', EXEC/'upstream/ASA'),
    ('wisig_access2022', 'wisig_cnn', 'WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF Fingerprinting', '10.1109/ACCESS.2022.3154790', 'https://github.com/WiSig-dataset/wisig-examples', Path('D:/crossatten/.execution-s65/references/wisig_official')),
    ('cai_lcomm2025', 'cai_domain_invariant', 'Receiver-Agnostic Radio Frequency Fingerprinting via Domain-Invariant Feature Learning', '10.1109/LCOMM.2025.3598034', 'https://github.com/Edith-xx/Receiver-agnostic-RFFI-CL-', Path('D:/crossatten/.execution-s65/references/cai_official')),
]


def identity(method):
    if method in ('HStem', 'FR', 'Long-Patch') or method.startswith('HStem'):
        return dict(paper_id='', method_family_id='', variant_id=method, external=False)
    name = method.lower()
    if 'shen-tifs22' in name or 'triplet' in name:
        family = 'shen_tifs22_triplet'
    elif 'length' in name:
        family = 'shen_length_versatile'
    elif name.startswith('ma'):
        family = 'ma_siamese'
    elif name.startswith('fan') or name.startswith('ib-rff'):
        family = 'ibrff'
    elif name.startswith('shen'):
        family = 'shen_tmc2024'
    elif name.startswith('ask'):
        family = 'asknet'
    elif name.startswith('wave'):
        family = 'wavemlp'
    elif name.startswith('wisigcnn'):
        family = 'wisig_cnn'
    elif name.startswith('cai'):
        family = 'cai_domain_invariant'
    elif name.startswith('asa'):
        family = 'asa'
    elif name.startswith('federated'):
        family = 'federated_contrastive'
    else:
        raise ValueError('Unregistered paper family: ' + method)
    paper = next(row[0] for row in PAPERS if row[1] == family)
    return dict(paper_id=paper, method_family_id=family, variant_id=method, external=True)


def create():
    rows, files = [], []
    for paper, family, title, doi, url, path in PAPERS:
        commit = ''
        evidence = 'PENDING_PIN'
        if path and path.is_dir():
            if (path/'.git').exists():
                commit = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
                evidence = 'OFFICIAL_REPOSITORY_PINNED'
            else:
                evidence = 'HISTORICAL_FILE_HASH_MANIFEST'
            for source in sorted(path.rglob('*')):
                if source.is_file() and '.git' not in source.parts and '__pycache__' not in source.parts and source.suffix in ('.py', '.md', '.sh', '.txt'):
                    files.append(dict(paper_id=paper, path=str(source), relative_path=source.relative_to(path).as_posix(), sha256=digest(source)))
        rows.append(dict(paper_id=paper, method_family_id=family, title=title, DOI=doi, official_repository=url, fixed_commit=commit, source_evidence=evidence))
    write_csv(RESULTS/'BASELINE_PAPER_REGISTRY.csv', rows)
    write(EVIDENCE/'UPSTREAM_FILES.json', dict(time=now(), files=files, no_upstream_main_or_loader_executed=True))
    return rows


if __name__ == '__main__':
    create()
