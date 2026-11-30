"""Rebuild the quantitative HStem figures from frozen aggregate evidence."""

from datetime import datetime, timezone
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

from build_tables import HERE, read_inputs
from paper_style import BLUE, GRAY, INK, MUTED, OCHRE, TEAL, WIDTH, apply_style


METADATA = {"CreationDate": datetime(2026, 11, 30, tzinfo=timezone.utc)}
RECEIVERS = (
    ("b200_mini_1", "B200-mini-1"), ("pluto_1", "Pluto-1"),
    ("rtl_2", "RTL-2"), ("rtl_5", "RTL-5"), ("rtl_7", "RTL-7"),
    ("b210_1", "B210-1"), ("rtl_1", "RTL-1"), ("rtl_3", "RTL-3"),
    ("rtl_6", "RTL-6"), ("rtl_9", "RTL-9"),
)
METHODS = (
    ("h0", "HStem", TEAL, "o", "#9bbcaa", ""),
    ("ma", "Ma Spec+Siamese", OCHRE, "D", "#e8c7a7", "//"),
    ("dann", "Shen-DANN", BLUE, "^", "#b7c9de", "\\\\"),
    ("ce", "Shen-CE", GRAY, "s", "#f1f0ee", ".."),
)
ARMS = (("P0", "Patch-Lite", GRAY, "s"), ("LP", "Long-Patch", BLUE, "^"),
        ("H0", "HStem", TEAL, "o"))
STYLES = (("P0", "Patch-Lite", GRAY, "s", "--"), ("S1", "S1", OCHRE, "D", ":"),
          ("H1", "H1", BLUE, "^", "-."), ("H0", "HStem", TEAL, "o", "-"))


def export(fig, name):
    path = HERE / "figures" / name
    fig.savefig(path.with_suffix(".pdf"), metadata=METADATA)
    svg = path.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": "2026-11-30"})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n")
    plt.close(fig)


def axes(ax, title, xlabel=None, ylabel=None):
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=3, color=INK)
    ax.set_title(title, loc="left", pad=5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def receiver_performance(data):
    records = data["ma"]["methods"]
    fig, (ax, delta) = plt.subplots(2, 1, figsize=(WIDTH, 2.75), sharex=True,
                                    height_ratios=[1.45, 1], layout="constrained")
    axes(ax, "(a) Native accuracy", ylabel="Accuracy (%)")
    axes(delta, "(b) Paired receiver difference", ylabel="HStem − Ma (pp)")
    pos = np.arange(len(RECEIVERS))
    for (key, name, _, _, fill, hatch), offset in zip(METHODS, [-.285, -.095, .095, .285]):
        y = [100*records[key]["receiver_accuracy"][r] for r, _ in RECEIVERS]
        ax.bar(pos+offset, y, width=.175, facecolor=fill, edgecolor=INK, linewidth=.45,
               hatch=hatch, label=name, zorder=3)
    ax.set(ylim=(0, 114), yticks=[0, 25, 50, 75, 100])
    ax.legend(loc="lower right", bbox_to_anchor=(1, .98), ncol=4,
              handlelength=1.35, handletextpad=.45, columnspacing=1.1, borderaxespad=0)
    ax.text(2, 106, "Held in fold 0", ha="center", va="center", color=GRAY, fontsize=8)
    ax.text(7, 106, "Held in fold 1", ha="center", va="center", color=GRAY, fontsize=8)
    values = [100*(records["h0"]["receiver_accuracy"][k]
                   - records["ma"]["receiver_accuracy"][k]) for k, _ in RECEIVERS]
    delta.axhline(0, color=MUTED, lw=.7)
    delta.vlines(pos, 0, values, color=TEAL, lw=.85)
    delta.scatter(pos, values, color=TEAL, s=13, zorder=3)
    delta.set(xticks=pos, xticklabels=[label for _, label in RECEIVERS],
              yticks=[-4, 0, 4, 8], ylim=(-5.45, 8.3), xlim=(-.48, 9.48))
    for axis in (ax, delta):
        axis.axvline(4.5, color=MUTED, ls=(0, (3, 3)), lw=.65)
    export(fig, "receiver_performance")


def efficiency(data):
    cost = data["gul_cost"]["rows"]
    records = data["ma"]["methods"]
    fig, (ax, rate) = plt.subplots(1, 2, figsize=(WIDTH, 1.83), sharey=True, layout="constrained")
    axes(ax, "(a) Parameter count", "Full-model parameters", "Native accuracy (%)")
    axes(rate, "(b) Shared GPU session", "Batch-128 throughput (packets/s)")
    ax.set(xscale="log", xlim=(93_000, 27_000_000), ylim=(92.6, 99.5),
           xticks=[1e5, 1e6, 1e7], xticklabels=["100k", "1M", "10M"], yticks=[93, 95, 97, 99])
    ax.xaxis.set_minor_formatter(NullFormatter())
    rate.set(xlim=(3450, 9200), xticks=[4000, 5500, 7000, 8500])
    rate.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    for key, name, color, marker, _, _ in METHODS:
        value = 100*records[key]["acc"]
        if key in cost:
            values = cost[key]["params"], cost[key]["batches"]["128"]["packets_per_second"]
        else:
            row = next(r for r in data["external_cost"]["rows"]
                       if (r["method"], r["view"]) == (key, "native"))
            values = row["params"], None
        for axis, x in zip((ax, rate), values):
            if x is None:
                continue
            axis.scatter(x, value, color=color, marker=marker, s=22, zorder=3)
            offset = ((6, 0) if key in ("h0", "ce") else (-6, 0)) if axis is ax else (
                (-6, 0) if key == "h0" else (6, 0))
            if axis is ax and key == "ce":
                offset = (-6, -3)
            if axis is ax and key == "dann":
                offset = (-6, 1)
            axis.annotate(name, (x, value), xytext=offset, textcoords="offset points",
                          ha="left" if offset[0] > 0 else "right", va="center", color=color, fontsize=8)
    nh, nm = (cost[k]["params"] for k in ("h0", "ma"))
    th, tm = (cost[k]["batches"]["128"]["packets_per_second"] for k in ("h0", "ma"))
    for axis, left, right, middle, label in [
        (ax, nh, nm, np.sqrt(nh*nm), f"{nm/nh:.0f}× parameter ratio"),
        (rate, tm, th, (tm+th)/2, f"{th/tm:.2f}× throughput"),
    ]:
        axis.plot([left, left, right, right], [98.1, 98.45, 98.45, 98.1], color=GRAY, lw=.7)
        axis.text(middle, 98.58, label, ha="center", va="bottom", fontsize=8)
    export(fig, "native_efficiency")


def paired_tokenizers(data):
    summary = {r["arm"]: r for r in data["structure"]["summary"]}
    params = {r["arm"]: r["params"] for r in data["method_geometry"]["accounting"]}
    contrast = next(r for r in data["structure"]["paired_comparisons"] if r["a"] == "H0")
    fig, (ax, paired) = plt.subplots(1, 2, figsize=(WIDTH, 2.42), layout="constrained",
                                     width_ratios=[1, 1.05])
    axes(ax, "(a) Six matched fits", ylabel="RX-equal accuracy (%)")
    axes(paired, "(b) HStem − Long-Patch", "Accuracy difference (pp)")
    fits = [summary[k]["fit_accuracies_pct"] for k, *_ in ARMS]
    assert np.allclose(np.subtract(fits[2], fits[1]), contrast["fit_deltas_pp"])
    for n, values in enumerate(zip(*fits)):
        ax.plot(range(3), values, color=MUTED, lw=.55, ls="-" if n < 3 else (0, (2, 2)), alpha=.65)
    for x, (key, _, color, marker) in enumerate(ARMS):
        ax.scatter([x]*6, fits[x], marker=marker, facecolor="white", edgecolor=color, s=15, lw=.65, zorder=3)
        y = summary[key]["accuracy_pct"]
        ax.scatter([x], [y], marker=marker, color=color, s=28, zorder=4)
    ax.set(xlim=(-.28, 2.28), ylim=(90.55, 98.43), yticks=[91, 93, 95, 97],
           xticks=range(3), xticklabels=[f"{name}\n{params[k]:,}" for k, name, *_ in ARMS])
    paired.axvline(0, color=MUTED, lw=.7)
    paired.set(xlim=(-.22, 5.9), ylim=(8.05, -.65), yticks=[0, 1, 2, 3, 4, 5, 7],
               yticklabels=["F0 / 201", "F0 / 202", "F0 / 203", "F1 / 201", "F1 / 202", "F1 / 203", "RX mean"])
    paired.axhline(5.8, color="#aeb0b1", lw=.55)
    paired.scatter(contrast["fit_deltas_pp"], range(6), color=TEAL, s=15, zorder=3)
    low, high = contrast["conditional_rx_ci95_pp"]
    center = contrast["mean_delta_pp"]
    paired.hlines(7, low, high, color=TEAL, lw=1)
    paired.vlines([low, high], 6.87, 7.13, color=TEAL, lw=.65)
    paired.scatter([center], [7], color=TEAL, marker="D", s=24, zorder=3)
    paired.text(5.62, 7.06, f"{center:+.3f} pp", color=TEAL, ha="right", va="center", fontsize=8)
    export(fig, "paired_tokenizers")


def mechanism(data):
    fig, (ax, factorial) = plt.subplots(1, 2, figsize=(WIDTH, 2.32), layout="constrained",
                                         width_ratios=[1.02, 1])
    axes(ax, "(a) Kernel and normalization controls", "Accuracy change (pp)")
    axes(factorial, "(b) BN × GELU", ylabel="RX-equal accuracy (%)")
    rows = {r["contrast"]: r for r in data["kernel_controls"]["contrasts"] if r["role"] == "dev_val"}
    comparisons = [
        ("S1-P0", "Round-trip parameterization", GRAY, "s"),
        ("H1-S1", "Expanded interpolated kernel", BLUE, "^"),
        ("H0-S2", "BN vs. channel affine", TEAL, "o"),
        ("S2-H2", "Restore channel affine", TEAL, "D"),
    ]
    ax.axvline(0, color=MUTED, lw=.7)
    for y, (key, _, color, marker) in enumerate(comparisons):
        row = rows[key]
        ax.hlines(y, *row["ci95_pp"], color=color, lw=1)
        ax.vlines(row["ci95_pp"], y-.08, y+.08, color=color, lw=.65)
        ax.scatter([row["mean_delta_pp"]], [y], marker=marker, color=color, s=21, zorder=3)
    ax.set(ylim=(3.6, -.6), xlim=(-.1, 1.42), yticks=range(4), xticks=[0, .5, 1.0],
           yticklabels=[r[1] for r in comparisons])
    f = data["factorial"]["A"]
    cells = {r["arm"]: r["accuracy_pct"] for r in f["dev_summary"]}
    for label, keys, color, marker, style in [
        ("With BN", ("LA", "H0"), TEAL, "o", "-"),
        ("Without BN", ("H2_LA", "H2"), OCHRE, "s", "--"),
    ]:
        factorial.plot([0, 1], [cells[k] for k in keys], color=color, marker=marker, ls=style, label=label)
    factorial.set(xlim=(-.23, 1.26), ylim=(95.89, 97.75), xticks=[0, 1],
                  xticklabels=["No GELU", "GELU"], yticks=[96, 96.5, 97, 97.5])
    factorial.legend(loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.0)
    factorial.text(.79, 96.76, f"Interaction {f['primary_interaction']['mean_delta_pp']:+.3f} pp",
                   ha="center", va="center", fontsize=8)
    export(fig, "mechanism_ablations")


def geometry(data):
    record = json.loads((HERE / "figure_data/pca_hstem_f0_s201.json").read_text(encoding="utf-8"))
    frozen = next(r for r in data["pca"]["rows"] if (r["arm"], r["fold"], r["seed"]) == ("H0", 0, 201))
    assert record["feature_sha256"] == frozen["feature_sha256"]
    assert len(record["centroids"]) == 50
    rows = data["geometry"]["geometry"]
    fig = plt.figure(figsize=(WIDTH, 3.23), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    axs = [fig.add_subplot(grid[0, col]) for col in range(3)]
    layers = ["tokens", "pre_mha", "final"]
    metrics = [("tx_to_within_class_ratio", r"(a) $J_w$"), ("tx_to_rx_centroid_ratio", r"(b) $J_c$"),
               ("conditional_rx", r"(c) $D_{\rm RX|TX}$")]
    for ax, (metric, title) in zip(axs, metrics):
        axes(ax, title)
        for key, name, color, marker, style in STYLES:
            y = [np.mean([r[metric] for r in rows if (r["arm"], r["layer"]) == (key, layer)])
                 for layer in layers]
            ax.plot(range(3), y, color=color, marker=marker, ls=style, ms=3.6, label=name)
            if metric == "tx_to_within_class_ratio" and key in ("P0", "H0"):
                ax.annotate(f"{y[-1]:.3f}", (2, y[-1]), xytext=(-5, 5 if key == "H0" else -10),
                            textcoords="offset points", ha="right", color=color, fontsize=8)
        ax.set(xlim=(-.15, 2.15), xticks=range(3), xticklabels=["Tokens", "Pre-MHA", "Final"])
    axs[0].set(ylim=(0, 6.6), yticks=[0, 2, 4, 6])
    axs[1].set(ylim=(0, 46), yticks=[0, 10, 20, 30, 40])
    axs[2].set(yscale="log", ylim=(.65*min(min(l.get_ydata()) for l in axs[2].lines), .053))
    pca = fig.add_subplot(grid[1, :2])
    axes(pca, "(d) HStem source-validation TX–RX centroids", "PC1", "PC2")
    colors = ("#31517e", "#974b2d", "#2e7161", "#8d628b", "#635722",
              "#437385", "#a66223", "#54633e", "#752e42", "#515256")
    points = record["centroids"]
    for tx, color, marker in zip(range(31, 41), colors, "os^DvP<Xh>"):
        cells = [row for row in points if row["tx"] == tx]
        pca.scatter([r["pc1"] for r in cells], [r["pc2"] for r in cells], label=str(tx),
                    color=color, marker=marker, s=14, linewidth=.45)
    pca.set_xticks(np.arange(-.8, .81, .4))
    pca.set_yticks(np.arange(-.6, .61, .3))
    key = fig.add_subplot(grid[1, 2])
    key.axis("off")
    tx_key = key.legend(*pca.get_legend_handles_labels(), loc="upper left", title="TX ID", ncol=5,
                       handletextpad=.2, columnspacing=.38, borderaxespad=0, labelspacing=.24, handlelength=.9)
    key.add_artist(tx_key)
    key.text(.01, .47, f"Fold 0, seed 201 · PCs {100*record['pc12_explained_variance']:.1f}%",
             transform=key.transAxes, fontsize=8)
    key.legend(*axs[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0, -.05),
               title="Panels (a)–(c)", ncol=2, handlelength=1.3, handletextpad=.3,
               columnspacing=.6, borderaxespad=0)
    export(fig, "representation_geometry")


if __name__ == "__main__":
    apply_style()
    inputs, _ = read_inputs()
    receiver_performance(inputs)
    efficiency(inputs)
    paired_tokenizers(inputs)
    mechanism(inputs)
    geometry(inputs)
