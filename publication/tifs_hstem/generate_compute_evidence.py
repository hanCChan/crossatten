from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
FREEZE = "8acda900df794283919399ad922fea75c002dcd1"
ROUND = "research/hstem_evidence_round3/"
ARMS = ("H0", "FR", "LP")
NAME = dict(zip(ARMS, ("HStem", "CM-LP-FR", "Long-Patch")))
COLOR = dict(zip(ARMS, ("#176178", "#AF501B", "#666373")))
MARK = dict(zip(ARMS, ("o", "s", "^")))
INPUTS = {}
plt.rcParams.update({
    "font.family": "STIXGeneral", "font.size": 9.5, "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "hstem-tifs",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#25303a", "text.color": "#25303a",
    "axes.edgecolor": "#65717b", "xtick.color": "#25303a",
    "ytick.color": "#25303a", "legend.frameon": False,
})


def frozen(path):
    data = subprocess.check_output(["git", "show", f"{FREEZE}:{path}"], cwd=ROOT)
    INPUTS[path] = hashlib.sha256(data).hexdigest()
    return data.decode("utf-8-sig")


def save(fig, name):
    for fmt, metadata in (("pdf", {"CreationDate": None, "ModDate": None}),
                          ("svg", {"Date": None})):
        fig.savefig(PAPER / "figures" / f"{name}.{fmt}", metadata=metadata)
    plt.close(fig)


def table(name, columns, head, rows):
    content = [rf"\begin{{tabular}}{{{columns}}}\toprule",
               " & ".join(head) + r"\\\midrule"]
    content += [" & ".join(row) + r"\\" for row in rows]
    content += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / f"{name}.tex").write_text("\n".join(content) + "\n", encoding="utf-8", newline="\n")


def architecture(result, gate):
    stage_macs = {
        "H0": (8192//4*32*48*8, 512*48*64*8, 128*64*64*8, 32*64*64*4),
        "FR": tuple(layer["macs"] for layer in gate["conv_layers"]),
        "LP": (32*64*4*340, 32*64*64),
    }
    assert {a: sum(v) for a, v in stage_macs.items()} == result["tokenizer_conv_macs"]
    fig, (diagram, ax) = plt.subplots(2, 1, figsize=(6.45, 3.32),
                                     gridspec_kw={"height_ratios": [1.16, 1]})
    fig.subplots_adjust(left=.19, right=.985, top=.96, bottom=.155, hspace=.47)
    diagram.set(xlim=(-.025, 1.08), ylim=(-.62, 2.75))
    diagram.axis("off")
    rows = {
        "H0": (("2,048×48", "k8 / s4 / p2"), ("512×64", "k8 / s4 / p2"),
               ("128×64", "k8 / s4 / p2"), ("32×64", "k4 / s4 / p0")),
        "FR": (("8,192×76", "pointwise"), ("8,192×32", "pointwise"),
               ("32×64", "two k160 branches"), ("32×64", "branch sum")),
        "LP": (("32×64", "grouped k340"), ("32×64", "pointwise")),
    }
    xs = (.105, .355, .605, .855)
    for i, arm in enumerate(ARMS):
        y = 2-i
        diagram.text(-.05, y, NAME[arm], transform=diagram.transData,
                     ha="right", va="center", fontweight="bold", color=COLOR[arm])
        pos = xs if arm != "LP" else xs[2:]
        diagram.annotate("", (pos[0]-.107, y), (-.02, y),
                         arrowprops={"arrowstyle":"->", "lw":.8, "color":COLOR[arm]})
        for j, (x, (shape, op)) in enumerate(zip(pos, rows[arm])):
            diagram.text(x, y, shape + "\n" + op, ha="center", va="center", fontsize=9,
                         linespacing=.95, bbox={"boxstyle":"round,pad=.27",
                                               "facecolor":"white", "edgecolor":COLOR[arm], "lw":.85})
            if j:
                diagram.annotate("", (x-.102, y), (pos[j-1]+.10, y),
                                 arrowprops={"arrowstyle":"->", "lw":.8, "color":COLOR[arm]})
    for y, arm in enumerate(ARMS):
        start = 0
        for j, mac in enumerate(stage_macs[arm]):
            width = mac/1e6
            ax.barh(y, width, left=start, height=.52, color=COLOR[arm],
                    alpha=[.97, .73, .54, .36][j], ec="white", lw=.5)
            if width >= 4:
                ax.text(start+width/2, y, f"{width:.2f}", ha="center", va="center",
                        color="white" if j == 0 else "#182733", fontsize=9)
            start += width
        ax.text(start+.55, y, f"{start:.2f}", va="center", fontsize=9)
    ax.set(yticks=range(3), yticklabels=[NAME[a] for a in ARMS], xlim=(0, 48),
           xlabel="Tokenizer convolution MACs (millions)")
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "s46_allocation")


def receiver_plot(comp):
    comparisons = {(x["a"], x["b"]): x for x in comp}
    first = comparisons["H0", "FR"]
    order = list(first["per_rx_delta_pp"])
    fig, ax = plt.subplots(figsize=(3.13, 2.5))
    fig.subplots_adjust(left=.27, right=.97, top=.89, bottom=.22)
    y = np.arange(len(order))
    for key, mark, col, offset in [(("H0","FR"), "o", COLOR["H0"], -.14),
                                   (("H0","LP"), "^", COLOR["LP"], .14)]:
        vals = [comparisons[key]["per_rx_delta_pp"][r] for r in order]
        ax.scatter(vals, y+offset, s=21, marker=mark, color=col, zorder=3,
                   label=f"vs. {NAME[key[1]]}")
    ax.set(xlim=(0, 5.7), xticks=range(6), yticks=y,
           yticklabels=[r.replace("_","-") for r in order], xlabel="HStem accuracy gain (pp)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.46, .99), ncol=2,
              columnspacing=.8, handletextpad=.35, fontsize=8.5)
    save(fig, "s46_receivers")


def efficiency(summaries, parameters, result, costs):
    fig, axes = plt.subplots(2, 3, figsize=(6.45, 3.28))
    fig.subplots_adjust(left=.054, right=.977, top=.885, bottom=.17, wspace=.35, hspace=.85)
    metrics = [
        ("Accuracy (%)", [summaries[a]["accuracy_pct"] for a in ARMS], (93.7, 98), ".3f"),
        ("Parameters (thousands)", [parameters[a]/1e3 for a in ARMS], (132, 141), ".2f"),
        ("Conv MACs (millions)", [result["tokenizer_conv_macs"][a]/1e6 for a in ARMS], (0, 49), ".2f"),
        ("B128 throughput (k pkt/s)", [costs[a,128]["packets_per_second"]/1e3 for a in ARMS],
         (0, 8.8), ".2f"),
        ("B128 peak memory (MiB)", [costs[a,128]["peak_allocated_bytes"]/2**20 for a in ARMS],
         (0, 970), ".0f"),
        ("B1 p95 latency (ms)", [costs[a,1]["p95_ms"] for a in ARMS], (0, 5.45), ".2f"),
    ]
    for ax, (title, values, span, fmt) in zip(axes.flat, metrics):
        ax.set(xlim=span, ylim=(-.5, 2.55), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(title, fontsize=10)
        for y, (arm, val) in enumerate(zip(ARMS, values)):
            ax.hlines(y, span[0], val, lw=1.3, color=COLOR[arm], alpha=.48)
            ax.scatter(val, y, s=26, marker=MARK[arm], color=COLOR[arm], zorder=3)
            ax.annotate(format(val, fmt), (val,y), (0,6), textcoords="offset points",
                        fontsize=8.4, ha="center", va="bottom")
        ax.invert_yaxis()
    handles = [plt.Line2D([], [], ls="", marker=MARK[a], color=COLOR[a], label=NAME[a]) for a in ARMS]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(.5, .005))
    save(fig, "s46_efficiency")


def perturbations(rows):
    selectors = {"Timing":"common_content", "CFO":"clean"}
    agg = {}
    fig, axes = plt.subplots(2, 2, figsize=(6.45, 4.30))
    fig.subplots_adjust(left=.102, right=.973, top=.895, bottom=.19, wspace=.32, hspace=.64)
    for col, (family, ref) in enumerate(selectors.items()):
        subset = [r for r in rows if r["family"] == family and r["reference"] == ref
                  and float(r["strength"])]
        primary = sorted((r for r in subset if r["pair"] == "H0/FR"), key=lambda r:int(r["strength"]))
        comparison = {r["strength"]: r for r in subset if r["pair"] == "H0/LP"}
        assert len(primary) == (6 if family == "Timing" else 8)
        x = range(len(primary))
        series = {
            "H0": [float(r["first_perturbed_accuracy"])*100 for r in primary],
            "FR": [float(r["second_perturbed_accuracy"])*100 for r in primary],
            "LP": [float(comparison[r["strength"]]["second_perturbed_accuracy"])*100 for r in primary],
        }
        ax = axes[0,col]
        for arm in ARMS:
            ax.plot(x, series[arm], marker=MARK[arm], markersize=4, color=COLOR[arm],
                    lw=1.15, label=NAME[arm])
        ax.set(xticks=list(x), xticklabels=[str(int(r["strength"])) for r in primary],
               ylim=(0, 100), yticks=np.arange(0, 101, 20),
               xlabel="Timing shift (samples)" if col == 0 else "CFO level (Hz)")
        ax.tick_params(axis="x", labelsize=8.5)
        ax.grid(axis="y", alpha=.2)
        if col == 0:
            ax.set_ylabel("Accuracy (%)")
        means = {}
        for pair in ("H0/FR", "H0/LP", "FR/LP"):
            selected = [r for r in subset if r["pair"] == pair]
            fields = ["log_drift_contribution", "log_separation_contribution", "log_ratio_advantage",
                      "first_pair_flip_rate", "second_pair_flip_rate",
                      "first_normalized_margin_loss", "second_normalized_margin_loss",
                      "first_drop_pp", "second_drop_pp"]
            means[pair] = {f:mean(float(r[f]) for r in selected) for f in fields}
            m = means[pair]
            assert abs(m[fields[0]]+m[fields[1]]-m[fields[2]]) < 1e-10
        agg[family] = {"accuracy_pct": {a:mean(series[a]) for a in ARMS}, "pairs": means,
                       "H0_wins_over_FR":sum(h>f for h,f in zip(series["H0"], series["FR"]))}
        ax = axes[1,col]
        for y, (p,m) in enumerate(means.items()):
            ax.barh(y+.13, m["log_drift_contribution"], height=.24, color="#176178")
            ax.barh(y-.13, m["log_separation_contribution"], height=.24, color="#D28B4C")
        ax.set(yticks=[0,1,2], yticklabels=["HStem / FR","HStem / LP","FR / LP"],
               xlim=(-.04, .145), xlabel="Mean log-ratio term")
        ax.tick_params(axis="y", length=0, labelsize=8.8)
        ax.invert_yaxis()
        ax.axvline(0, color="#56616a", lw=.75)
        ax.grid(axis="x", alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.54, .995))
    handles = [plt.Rectangle((0,0),1,1,color=c,label=t) for c,t in
               (("#176178","Lower feature drift"),("#D28B4C","Larger TX separation"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(.54,.005))
    save(fig, "s48_perturbations")
    return agg


def main():
    result = json.loads(frozen(ROUND+"S46C_RESULTS.json"))
    fit = list(csv.DictReader(io.StringIO(frozen(ROUND+"S46C_PER_FIT.csv"))))
    gate_doc = json.loads(frozen("research/s46b_compute_matched_fr/S46B_ENGINEERING_GATE.json"))
    gate = gate_doc["checks"][0]
    protocol = json.loads(frozen(ROUND+"S46C_PROTOCOL.json"))
    seal = json.loads(frozen(ROUND+"S46C_SEAL.json"))
    history = json.loads(frozen("24-lora-external-audit/HISTORY_AUDIT.json"))
    native_session = json.loads(frozen("24-lora-external-audit/phase2/budget_update/EVALUATION_baseline48.json"))
    assert native_session["device"] == "cpu"
    historical_hashes = {
        f"H0/f{r['job']['fold']}/s{r['job']['seed']}":r["artifacts"]["model.pt"]["sha256"]
        for r in history["frozen_hstem_checkpoints"]
    }
    assert len(historical_hashes) == 6
    assert historical_hashes == {k:v for k,v in protocol["historical_reference_digests"].items()
                                 if k.startswith("H0/")}
    for row in result["receiver_records"]:
        if row["arm"] == "H0":
            assert row["checkpoint_sha256"] == historical_hashes[f"H0/f{row['fold']}/s{row['seed']}"]
    assert seal["optimizer_steps"] == result["optimizer_steps"] == 150000
    frozen(ROUND+"S48A_FROZEN.json")
    frozen(ROUND+"S48B_EXECUTION.json")
    rows = list(csv.DictReader(io.StringIO(frozen(ROUND+"S48B_PRIMARY_SUMMARY.csv"))))
    for leaf in ("S46C_EXECUTION_AUDIT.json", "S48B_FEATURES.csv", "S48B_DECISIONS.csv",
                 "S48B_DECOMPOSITION.csv", "S48B_PAIR_FLIPS.csv"):
        frozen(ROUND+leaf)
    frozen("research/s48_feature_stability/metrics.py")
    frozen("research/s48_feature_stability/perturbations.py")
    native = list(csv.DictReader(io.StringIO(
        frozen("publication/tifs_hstem/figure_data/confusion_native_per_rx.csv"))))
    summaries = {r["arm"]:r for r in result["summaries"]}
    parameters = {"H0":133690, "FR":gate["whole_model_parameters"], "LP":138346}
    costs = {(r["arm"],r["batch"]):r for r in result["costs"]["measurements"]}
    assert len(fit) == 18 and len(result["receiver_records"]) == 90 and result["fits"] == 6
    assert result["comparisons"][0]["primary_decision_met"]
    for arm in ARMS:
        assert abs(mean(float(r["accuracy_pct"]) for r in fit if r["arm"] == arm)
                   - summaries[arm]["accuracy_pct"]) < 1e-10
        assert len(costs[arm,1]["raw_ms"]) == len(costs[arm,128]["raw_ms"]) == 30
    native_rows = [r for r in native if r["method"] == "h0"]
    assert len(native_rows) == 1000, {r["method"] for r in native}
    native_correct = {rx:sum(int(r["count"]) for r in native_rows if r["rx"] == rx
                            and r["true_tx"] == r["predicted_tx"])
                      for rx in summaries["H0"]["per_rx_accuracy_pct"]}
    common_correct = {rx:round(acc*60) for rx,acc in summaries["H0"]["per_rx_accuracy_pct"].items()}
    native_fit_file = "24-lora-external-audit/phase2/budget_update/PER_RX.csv"
    native_fit = {(int(r["fold"]), int(r["seed"]), r["rx"]):round(2000*float(r["acc"]))
                  for r in csv.DictReader(io.StringIO(frozen(native_fit_file)))
                  if r["method"] == "h0" and r["view"] == "native"}
    common_fit = {(r["fold"], r["seed"], r["rx"]):round(2000*r["acc"])
                  for r in result["receiver_records"] if r["arm"] == "H0"}
    assert len(native_fit) == 30 and native_fit.keys() == common_fit.keys()
    fits_changed = [
        {"fold":f, "seed":s, "rx":r, "native_correct":native_fit[f,s,r],
         "common_correct":common_fit[f,s,r]}
        for f,s,r in sorted(native_fit) if native_fit[f,s,r] != common_fit[f,s,r]
    ]
    assert len(fits_changed) == 5
    assert sum(native_correct.values()) == 58400 and sum(common_correct.values()) == 58401
    changes = {r:common_correct[r]-n for r,n in native_correct.items() if common_correct[r] != n}
    architecture(result, gate)
    receiver_plot(result["comparisons"])
    efficiency(summaries, parameters, result, costs)
    mechanism = perturbations(rows)
    table("s46_summary", "lrrrrr", ["Tokenizer","Parameters","Conv MACs","Accuracy","Macro-F1","Worst RX"],
          [[NAME[a], f"{parameters[a]:,}", f"{result['tokenizer_conv_macs'][a]:,}",
            *(f"{summaries[a][key]:.3f}" for key in
              ("accuracy_pct","macro_f1_pct","worst_rx_accuracy_pct"))] for a in ARMS])
    pairs = {(int(r["fold"]),int(r["seed"]),r["arm"]):float(r["accuracy_pct"]) for r in fit}
    table("s46_fits", "rrrrrr", ["Fold","Seed","HStem","FR","LP",r"$\Delta_{\rm H-F}$"],
          [[str(f), str(s), *(f"{pairs[f,s,a]:.2f}" for a in ARMS),
            f"{pairs[f,s,'H0']-pairs[f,s,'FR']:+.2f}"] for f in (0,1) for s in (201,202,203)])
    table("s46_cost", "lrrrrrrr",
          ["Tokenizer","B1 p50","B1 p95","B1 MiB","B128 p50","B128 p95","B128 MiB","B128 pkt/s"],
          [[NAME[a], f"{costs[a,1]['median_ms']:.3f}", f"{costs[a,1]['p95_ms']:.3f}",
            f"{costs[a,1]['peak_allocated_bytes']/2**20:.2f}", f"{costs[a,128]['median_ms']:.3f}",
            f"{costs[a,128]['p95_ms']:.3f}", f"{costs[a,128]['peak_allocated_bytes']/2**20:.2f}",
            f"{costs[a,128]['packets_per_second']:,.1f}"] for a in ARMS])
    mechanism_rows = []
    for family, data in mechanism.items():
        for pair, row in data["pairs"].items():
            mechanism_rows.append([
                family, pair.replace("H0", "H"),
                f"{100*row['first_pair_flip_rate']:.2f} / {100*row['second_pair_flip_rate']:.2f}",
                f"{row['first_normalized_margin_loss']:.3f} / {row['second_normalized_margin_loss']:.3f}",
                *(f"{row[k]:+.4f}" for k in ("log_drift_contribution", "log_separation_contribution",
                                             "log_ratio_advantage"))])
    table("s48_interventions", "@{}llrrrrr@{}", ["Test","Pair",r"Flips (\%)","Margin",
          "Drift", "Sep.", "Sum"], mechanism_rows)
    report = {
        "frozen_commit": FREEZE, "source_sha256": INPUTS,
        "artifacts": {
            "s46_allocation": ["S46B_ENGINEERING_GATE.json::checks[0].conv_layers",
                               "S46C_RESULTS.json::tokenizer_conv_macs", "HStem and LP layer shapes in main.tex"],
            "s46_receivers": ["S46C_RESULTS.json::comparisons[*].per_rx_delta_pp"],
            "s46_efficiency": ["S46C_RESULTS.json::summaries,costs,tokenizer_conv_macs",
                               "S46B_ENGINEERING_GATE.json::checks[0].whole_model_parameters"],
            "s46_summary.tex": ["S46C_RESULTS.json::summaries,tokenizer_conv_macs", "registered model sizes"],
            "s46_fits.tex": ["S46C_PER_FIT.csv::arm,fold,seed,accuracy_pct"],
            "s46_cost.tex": ["S46C_RESULTS.json::costs.measurements"],
            "s48_perturbations": ["S48B_PRIMARY_SUMMARY.csv::family,strength,reference,pair and plotted metric columns"],
            "s48_interventions.tex": ["S48B_PRIMARY_SUMMARY.csv::log terms, margin losses, and pair-specific flip rates"],
        },
        "native_correct": native_correct, "common_correct": common_correct,
        "changed_receiver_net_correct": changes, "changed_fit_receiver_rows": fits_changed,
        "perturbation_nonzero_level_means": mechanism,
        "parameter_counts": parameters, "H0_reference_checkpoint_sha256": historical_hashes,
    }
    (PAPER/"COMPUTE_EVIDENCE_MANIFEST.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8", newline="\n")
    print("Generated four vector figures and four tables from the frozen evidence.")


if __name__ == "__main__":
    main()
