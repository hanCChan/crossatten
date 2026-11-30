"""Export 50 aggregate PCA centroids from the first registered HStem source fit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from build_tables import HERE, read_inputs


def export(source):
    data, origins = read_inputs()
    record = next(row for row in data["pca"]["rows"]
                  if (row["arm"], row["fold"], row["seed"]) == ("H0", 0, 201))
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != record["feature_sha256"]:
        raise ValueError("Expected the registered HStem fold-0 seed-201 source embedding")
    with np.load(source, allow_pickle=False) as features:
        z = features["final"].astype(float)
        tx, rx = features["y"], features["rx"]
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    z -= z.mean(axis=0)
    values, vectors = np.linalg.eigh(z.T @ z)
    order = np.argsort(values)[::-1][:2]
    basis = vectors[:, order].copy()
    for column in basis.T:
        if column[np.argmax(np.abs(column))] < 0:
            column *= -1
    coords = z @ basis
    explained = float(values[order].sum()/values.sum())
    assert np.isclose(explained, record["pc12_explained_variance"], atol=1e-10)
    cells = []
    for t in range(10):
        for r in range(5):
            selection = (tx == t) & (rx == r)
            assert selection.sum() == 40
            centroid = coords[selection].mean(axis=0)
            cells.append({"tx": t+31, "rx_index": r, "pc1": round(float(centroid[0]), 8),
                          "pc2": round(float(centroid[1]), 8), "n": 40})
    return {
        "arm": "H0", "fold": 0, "seed": 201, "feature_sha256": digest,
        "selection": "First registered HStem fold and seed; every TX-RX cell",
        "pc12_explained_variance": explained, "pca_provenance": origins["pca"], "centroids": cells,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs='?', help="Registered frozen source-validation feature NPZ")
    parser.add_argument('--packet-comparison',action='store_true',help='Export all fixed P0/H0 fold-0 seed-201 packet coordinates from the verified handoff')
    args = parser.parse_args()
    if args.packet_comparison:
        from export_feature_visualization import main
        main()
        raise SystemExit(0)
    if args.source is None:parser.error('source or --packet-comparison is required')
    target = HERE / "figure_data/pca_hstem_f0_s201.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(export(args.source), indent=2) + "\n", encoding="utf-8", newline="\n")
