"""Apply the registered 25-class heads and verify model interfaces on synthetic IQ."""
from pathlib import Path
import sys

import torch

from audit import HERE, ROOT, sha, write_json

for folder in ("research/s46b_compute_matched_fr", "research/s47_independent_lora",
               "research/hstem_evidence_round3", "lib"):
    sys.path.insert(0, str(ROOT / folder))

from cm_lp_fr import build_fr, convolution_accounting, shared_hash, stable_seed
from compatibility_gate import build as build_existing
from s47_common_band import CommonBandShenCE

MODELS = ("HStem-MHA", "CM-LP-FR-MHA", "Long-Patch-MHA", "Shen-CE-common-band")
DIRECTIONS = (("RX1", "RX2"), ("RX2", "RX1"))
SEEDS = (5101, 5102, 5103)


def build(arm, seed):
    if arm == "CM-LP-FR-MHA":
        return build_fr(seed, classes=25)
    if arm == "Shen-CE-common-band":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return CommonBandShenCE()
    if arm in ("HStem-MHA", "Long-Patch-MHA"):
        return build_existing(arm, seed)
    raise ValueError(f"Unknown registered arm {arm}")


def data_seed(source, target, seed_label):
    return stable_seed("S49-OSU-Outdoor-DiffTx", source, target, seed_label)


def main():
    torch.set_num_threads(2)
    x = torch.randn(2, 2, 8192, generator=torch.Generator().manual_seed(49001))
    labels = torch.tensor([0, 24])
    arms = {}
    pairings = []
    for source, target in DIRECTIONS:
        for label in SEEDS:
            seed = data_seed(source, target, label)
            h = {}
            for arm in MODELS:
                model = build(arm, seed)
                tokenizer = arm != "Shen-CE-common-band"
                if tokenizer:
                    h[arm] = shared_hash(model)
                if arm in arms:
                    continue
                model.train()
                out = model(x)
                if out.shape != (2, 25) or not torch.isfinite(out).all():
                    raise RuntimeError(f"Incompatible model output {arm}")
                torch.nn.functional.cross_entropy(out, labels).backward()
                if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise RuntimeError(f"Missing or invalid gradient for {arm}")
                spec = {"parameters": sum(p.numel() for p in model.parameters()),
                        "logits_shape": list(out.shape), "finite_gradients": True}
                if tokenizer:
                    layers = convolution_accounting(model.net.embedder.cnn_stem.tokenize)
                    spec.update(conv_tokenizer_macs=sum(s["macs"] for s in layers), conv_tokenizer_layers=layers)
                arms[arm] = spec
            if len(set(h.values())) != 1:
                raise RuntimeError(f"Shared initialization mismatch at {source}/{label}")
            pairings.append({"source": source, "target": target, "seed_label": label, "data_seed": seed,
                             "shared_sha256": next(iter(h.values()))})
    if arms["HStem-MHA"]["conv_tokenizer_macs"] != arms["CM-LP-FR-MHA"]["conv_tokenizer_macs"]:
        raise RuntimeError("Tokenizer convolution budget mismatch")
    result = {"status": "PASS_SYNTHETIC_ONLY", "model_specs": arms, "paired_initialization": pairings,
              "scientific_model_inference": 0, "formal_fits": 0, "optimizer_steps": 0,
              "torch": torch.__version__, "code_sha256": sha(Path(__file__))}
    write_json(HERE / "S49_MODEL_GATE.json", result)
    print("Four 25-class interfaces and six paired initializations verified.", flush=True)


if __name__ == "__main__":
    main()
