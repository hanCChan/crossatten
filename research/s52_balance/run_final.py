"""Execute the selected source-only S52 strategy, then bind all nine sealed fits."""
from balance_common import *
from balance_training import fit


def final_context():
    spec=verify_registration()
    decision=read_json(PUB/"S52_DECISION.json")
    if decision["registration_sha256"]!=sha(PUB/"S52_REGISTRATION.json"):
        raise ValueError("Selection registration differs")
    binding=read_json(PUB/"S52_FINAL_BINDING.json")
    if binding["decision_sha256"]!=sha(PUB/"S52_DECISION.json") or binding["strategy"]!=decision["selected"]:
        raise ValueError("Selection changed after final freeze")
    root=Path(binding["root"])
    jobs=spec["final"]["jobs"]
    fits=[verify_fit(root/job["id"],job,binding["fit_provenance"]) for job in jobs]
    if fits!=binding["fits"] or sum(f["updates"] for f in fits)!=113400:
        raise ValueError("Incomplete nine-model seal")
    return root,jobs,fits,binding


def run():
    spec=verify_registration()
    decision=read_json(PUB/"S52_DECISION.json")
    strategy=decision["selected"]
    if decision["registration_sha256"]!=sha(PUB/"S52_REGISTRATION.json") or strategy not in ("A2","A3","A4"):
        raise ValueError("Invalid source decision")
    provenance=dict(registration_sha256=sha(PUB/"S52_REGISTRATION.json"),
                    decision_sha256=sha(PUB/"S52_DECISION.json"),runner_sha256=sha(Path(__file__)))
    write_json(PUB/"S52_FINAL_FREEZE.json",dict(strategy=strategy,provenance=provenance,
              author_instruction="Execute selected S52 strategy in three tokenizers and three original paired seeds",
              source_arrays={r:verified_arrays()[r]["sha256"] for r in SOURCE},jobs=spec["final"]["jobs"]))
    if strategy=="A2":
        old=read_json(PREVIOUS/"final/S51_C_CHECKPOINT_SEAL.json")
        root,fit_provenance=PREVIOUS/"final",old["provenance"]
        fits=[verify_fit(root/job["id"],job,fit_provenance) for job in spec["final"]["jobs"]]
    else:
        root,fit_provenance=FINAL,provenance
        with exclusive(FINAL):
            source=load_arrays(BASE/"source",SOURCE,verified_arrays())
            for job in spec["final"]["jobs"]:
                fit(FINAL/job["id"],job,strategy,source,provenance)
            fits=[verify_fit(FINAL/job["id"],job,provenance) for job in spec["final"]["jobs"]]
    write_json(PUB/"S52_FINAL_BINDING.json",dict(strategy=strategy,root=root.as_posix(),fit_provenance=fit_provenance,
              decision_sha256=sha(PUB/"S52_DECISION.json"),fits=fits,new_fits=0 if strategy=="A2" else 9,
              new_updates=0 if strategy=="A2" else 113400))
    final_context()
    print("S52 all nine final weights sealed",strategy,flush=True)


if __name__=="__main__":
    run()
