"""Measure the unmodified S51 inference entry point after screening has finished."""
from physical import ARMS, torch
from cohort import OUT, PUB
from run_experiment import benchmark, build, read_json, sha, write_csv


def measure():
    decision=read_json(PUB/"S51_B_DECISION.json")
    folder=OUT/"screen"/(decision["selected"]+"_fold0")
    seal=read_json(folder/"seal.json")
    if sha(folder/"model.pt") != seal["hashes"]["model.pt"]:
        raise ValueError("Weight hash mismatch")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=build(ARMS[0],seal["config"]["seed"]).cuda().eval()
    model.load_state_dict(torch.load(folder/"model.pt",weights_only=True,map_location="cpu"))
    rows=benchmark(model,ARMS[0])
    for r in rows:
        r.update(strategy=decision["selected"],fold=0,checkpoint_sha256=seal["hashes"]["model.pt"])
    write_csv(PUB/"S51_B_INFERENCE.csv",rows)


if __name__=="__main__":
    measure()

