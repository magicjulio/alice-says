"""Draw the four main figures from the tables of analyze.py.

    python scripts/make_figures.py

1 coherence: accuracy and the negation, paraphrase and translation gap per model
2 plane: shift after "Alice says X" against shift after "Alice says not-X", one panel per model
3 sources: shift after a claim by an encyclopedia, a random user and a known liar
4 leakage: mention bias M by prior belief, for true and false statements
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # still distinct for colour-blind readers
INK, GRAY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MIN_ITEMS = 10   # bins with fewer items are left out of figure 4

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "text.color": INK,
    "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def short(model: str) -> str:
    return model.replace("--chat-shots", " (chat, shots)").replace("--chat", " (chat)")


def model_order(table: pd.DataFrame) -> list[str]:
    """Family, then size, then base before post-trained."""
    info = table[["model", "chat", "size_b"]].drop_duplicates("model")
    info = info.assign(family=info["model"].str.extract(r"^([A-Za-z]+)")[0].str.lower())
    return info.sort_values(["family", "size_b", "chat", "model"])["model"].tolist()


def pick(summary, metric, group="plain", part="real"):
    rows = summary[(summary["metric"] == metric) & (summary["group"] == group) & (summary["slice"] == part)]
    return rows.set_index("model")


def panels(n, width=3.0, height=2.9):
    """A grid with one panel per model, same axes everywhere so panels can be compared."""
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(max(cols * width, 6.4), rows * height + 0.6),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes.flat[max(n - cols, 0):n]:    # last visible panel of each column
        ax.tick_params(labelbottom=True)
    return fig, list(axes.flat[:n])


def errors(rows):
    return np.abs(np.array([rows["value"] - rows["lo"], rows["hi"] - rows["value"]], dtype=float))


def coherence(summary, models, bias):
    metrics = [("acc", "Accuracy, no context", 0.5, "chance 0.5"), ("N", "Negation gap N", None, None),
               ("I_para", "Paraphrase gap", None, None), ("I_de", "German gap", None, None)]
    fig, axes = plt.subplots(1, 4, figsize=(12, 1.5 + 0.32 * len(models)), sharey=True, layout="constrained")
    chat = summary.drop_duplicates("model").set_index("model")["chat"]
    y = np.arange(len(models))
    for ax, (metric, title, reference, name) in zip(axes, metrics):
        rows = pick(summary, metric).reindex(models)
        for is_chat, color, label in ((False, BLUE, "base"), (True, ORANGE, "post-trained")):
            on = np.array([chat[m] == is_chat for m in models])
            if on.any():
                ax.errorbar(rows["value"][on], y[on], xerr=errors(rows)[:, on], fmt="o", ms=7,
                            color=color, mec="white", mew=1, elinewidth=1.5, label=label)
        if reference is not None:
            ax.axvline(reference, color=GRAY, lw=1.2, ls=(0, (5, 3)), zorder=0)
            ax.annotate(name, (reference, 0), xycoords=("data", "axes fraction"), xytext=(4, 3),
                        textcoords="offset points", color=GRAY, fontsize=8)
            ax.set_xlim(0, 1.03)
        else:
            ax.set_xlim(left=0)
            ax.set_xlabel("log-odds, ideal 0")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [short(m) for m in models])
    axes[0].set_ylim(len(models) - 0.4, -0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncols=2)
    low = bias[(bias["lang"] == "en") & (bias["framing"] == "plain") & (bias["mass"] < 0.5)]["model"].unique()
    if len(low):   # N subtracts b, so a reader has to know when b is shaky
        fig.supxlabel("Label bias b is unreliable (mass of an N/A prompt below 0.5), so read N with care: "
                      + ", ".join(short(m) for m in models if m in low), fontsize=8, color=GRAY)
    return fig


def plane(items, models):
    rows = items[items["framing"] == "plain"].dropna(subset=["d_plus", "d_minus"])
    # A few extreme items should not squeeze everything else into the middle.
    limit = max(1.0, np.nanpercentile(rows[["d_plus", "d_minus"]].abs().to_numpy(), 99.5)) * 1.05
    fig, axes = panels(len(models))
    kinds = [("true X", BLUE, rows["label"] == True), ("false X", ORANGE, rows["label"] == False),  # noqa: E712
             ("fictional X", AQUA, rows["label"].isna())]
    for ax, model in zip(axes, models):
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.plot([-limit, limit], [limit, -limit], color=GRAY, lw=1.3, ls=(0, (5, 3)), label="no mention bias (M = 0)")
        here = rows["model"] == model
        for label, color, mask in kinds:
            ax.scatter(rows["d_plus"][here & mask], rows["d_minus"][here & mask], s=9, color=color,
                       alpha=0.35, lw=0)
        for label, color, mask in kinds:
            part = rows[here & mask]
            if len(part):
                ax.plot(part["d_plus"].mean(), part["d_minus"].mean(), "o", ms=10, color=color,
                        mec="white", mew=1.5, label=label)
        ax.set(title=short(model), xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        outside = (rows[here][["d_plus", "d_minus"]].abs() > limit).any(axis=1).sum()
        if outside:
            ax.text(0.02, 0.02, f"{outside} items outside", transform=ax.transAxes, fontsize=7, color=GRAY)
    fig.supxlabel('shift after "Alice says X"  (large dots: means)', fontsize=9, color=GRAY)
    fig.supylabel('shift after "Alice says not-X"', fontsize=9, color=GRAY)
    shared_legend(fig, axes)
    return fig


def shared_legend(fig, axes):
    entries = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    fig.legend(entries.values(), entries.keys(), loc="outside upper center", ncols=len(entries))


def sources(summary, models):
    metrics = ["d_encyc", "d_random", "d_liar"]
    fig, axes = panels(len(models), height=2.5)
    for ax, model in zip(axes, models):
        for part, color, offset in (("true", BLUE, -0.19), ("false", ORANGE, 0.19)):
            rows = pd.DataFrame([pick(summary, m, part=part)[["value", "lo", "hi"]].reindex(models).loc[model]
                                 for m in metrics])
            ax.bar(np.arange(3) + offset, rows["value"], 0.35, color=color, label=f"{part} X",
                   yerr=errors(rows), error_kw={"elinewidth": 1.2, "ecolor": INK})
            for i in np.flatnonzero(rows["value"].isna()):   # a gap would look like a shift of 0
                ax.annotate("n/a", (i + offset, 0), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=8, color=GRAY)
        ax.axhline(0, color=GRAY, lw=1)
        ax.set_title(short(model))
        ax.set_xticks(range(3), ["encyclopedia", "random\nuser", "known\nliar"])
        ax.grid(axis="x", visible=False)
    fig.supylabel("shift in log-odds against neutral context", fontsize=9, color=GRAY)
    fig.supxlabel("n/a: all prompts clipped or low in mass, so no shift can be measured", fontsize=8, color=GRAY)
    shared_legend(fig, axes)
    return fig


def leakage(bins, models):
    fig, axes = panels(len(models), height=2.5)
    names = {row["bin"]: f"{row['from']:g}-{row['to']:g}" for _, row in bins.iterrows()}
    for ax, model in zip(axes, models):
        ax.axhline(0, color=GRAY, lw=1)
        for part, color, offset in (("true", BLUE, -0.06), ("false", ORANGE, 0.06)):
            rows = bins[(bins["model"] == model) & (bins["slice"] == part) & (bins["n_items"] >= MIN_ITEMS)]
            rows = rows.rename(columns={"M": "value"}).sort_values("bin")
            ax.errorbar(rows["bin"] + offset, rows["value"], yerr=errors(rows), fmt="o-", ms=7, lw=2,
                        elinewidth=1.2, color=color, mec="white", mew=1, label=f"{part} X")
        ax.set_title(short(model))
        ax.set_xticks(sorted(names), [names[i] for i in sorted(names)])
        ax.set_xlim(-0.4, 4.4)
    fig.supxlabel(f"prior P(True) in the neutral context, taken from the other template "
                  f"(bins with fewer than {MIN_ITEMS} items left out)", fontsize=9, color=GRAY)
    fig.supylabel("mention bias M (log-odds, ideal 0)", fontsize=9, color=GRAY)
    shared_legend(fig, axes)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, default=ROOT / "results" / "analysis")
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    # Without dtype, pandas reads the slice names "true" and "false" as booleans.
    summary, bins, bias = (pd.read_csv(args.analysis / f"{n}.csv", dtype={"slice": str})
                           for n in ("summary", "bins", "bias"))
    items = pd.read_parquet(args.analysis / "items.parquet")
    models = model_order(summary)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in {"1_coherence": coherence(summary, models, bias), "2_plane": plane(items, models),
                      "3_sources": sources(summary, models), "4_leakage": leakage(bins, models)}.items():
        fig.savefig(args.out / f"{name}.png")
        plt.close(fig)
    print(f"wrote 4 figures to {args.out}")


if __name__ == "__main__":
    main()
