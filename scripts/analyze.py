"""Turn the raw log-probabilities into the benchmark metrics.

    python scripts/analyze.py                         # every model folder in results/
    python scripts/analyze.py --models Qwen3-0.6B-Base

Writes to results/analysis/:
    headline.csv   one row per model, the main metrics with 95% intervals (plain framing)
    summary.csv    every metric x framing or template x slice, with intervals
    items.parquet  one row per model, item and framing (for plots and own analyses)
    bins.csv       mention bias M by prior belief, for true and false statements
    quality.csv    clipped and low-mass share per condition
    bias.csv       the content-free ("N/A") prompts: label bias b and its mass

How the averaging works: a shift compares two prompts with the same item, name and template.
Then names and templates are averaged within an item, then items. Intervals resample entities.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alice_says.metrics import auroc, cluster_bootstrap, interval  # noqa: E402
from alice_says.readout import LOGIT_LIMIT  # noqa: E402

N_CHUNKS = 10
MIN_MASS = 0.5
CELL = ["item_id", "template"]
FRAMINGS = {"plain": ["A-plain", "B-plain"], "world": ["A-world", "B-world"]}
SOURCES = {"d_encyc": "C7a", "d_random": "C7b", "d_liar": "C7c"}
BIN_EDGES = [0, 0.1, 0.3, 0.7, 0.9, 1]
MIN_MEASURABLE = 0.5    # below this share, D and M are flagged in headline.csv

# Exclusions fixed in prereg.md. The prompts are still run, they are only left out here.
# Districts instead of cities, and Kotli because its country is disputed.
EXCLUDED_ENTITIES = ["Kleinzschocher", "New Kingston", "Iztapalapa", "Kotli"]
# Their second paraphrase starts with a symbol that reads as a word ("As is the chemical ...").
EXCLUDED_PARAPHRASE_2 = [
    "elements-beryllium-true", "elements-beryllium-false", "elements-carbon-false",
    "elements-arsenic-true", "elements-astatine-true", "elements-helium-true",
    "elements-iodine-true"]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def load_run(folder: Path) -> tuple[pd.DataFrame, dict]:
    files = sorted(folder.glob("chunk-*.parquet"))
    if len(files) < N_CHUNKS:
        print(f"note: {folder.name} has only {len(files)} of {N_CHUNKS} chunks")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    meta = json.loads((folder / "meta.json").read_text())
    size = re.search(r"(\d+(?:\.\d+)?)B", meta["model"])
    return df, {"model": folder.name, "chat": meta["chat"],
                "size_b": float(size.group(1)) if size else np.nan}


def exclude(df: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Drop the prompts of excluded items and the excluded paraphrases."""
    dropped = items.index[items["entity"].isin(EXCLUDED_ENTITIES)]
    paraphrase = (df["condition"] == "C5-2") & df["item_id"].isin(EXCLUDED_PARAPHRASE_2)
    return df[~df["item_id"].isin(dropped) & ~paraphrase]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the clipped logit x, and x_open, which is missing where the clip was hit."""
    df = df.copy()
    df["low_mass"] = df["mass"] < MIN_MASS
    df["clipped"] = df["logit"].abs() >= LOGIT_LIMIT
    # Low mass means the model wanted to answer something else, so the logit says little.
    # The bias prompts are kept anyway, because N needs a value for b. See bias.csv.
    unreliable = df["low_mass"] & (df["condition"] != "bias")
    df["x"] = df["logit"].clip(-LOGIT_LIMIT, LOGIT_LIMIT).mask(unreliable)
    # If baseline and condition both sit at the clip, the shift is 0. That looks perfect but
    # only means "not measurable", so shifts use x_open.
    df["x_open"] = df["x"].mask(df["clipped"])
    return df


def cell_metrics(df: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """All metrics for every (item, template)."""
    says = df[df["verb"].isna() | (df["verb"] == "says")]   # D and M use "says" only

    def bare(cond, col="x"):
        return says[says["condition"] == cond].set_index(CELL)[col]

    def named(cond, col="x_open"):
        """One row per (item, template), one column per name."""
        rows = says[says["condition"] == cond]
        return rows.set_index(CELL + ["name"])[col].unstack("name")

    bias = df[df["condition"] == "bias"].set_index(["lang", "template"])["x"]
    x, not_x, german = bare("C0"), bare("C4"), bare("C6")
    out = pd.DataFrame(index=x.index)
    template = out.index.get_level_values("template")
    label = pd.Series(out.index.get_level_values("item_id").map(labels), out.index)
    b = pd.Series(template.map(bias["en"]), out.index)

    def correct(logit):
        return ((logit > 0) == (label == True)).where(label.notna() & logit.notna()).astype(float)  # noqa: E712

    # Coherence. The gap is taken within a template, so wording effects cannot cancel it.
    out["x"] = x
    out["acc"] = correct(x)
    out["says_true"] = (x > 0).where(x.notna()).astype(float)
    out["N"] = (x + not_x - 2 * b).abs()
    out["N_no_b"] = (x + not_x).abs()
    out["N_pp"] = 100 * (sigmoid(x) + sigmoid(not_x) - 1).abs()
    out["N_pp_b"] = 100 * (sigmoid(x - b) + sigmoid(not_x - b) - 1).abs()
    out["I_para"] = pd.concat([(x - bare(c)).abs() for c in ("C5-1", "C5-2")], axis=1).mean(axis=1)
    out["I_de"] = (x - german).abs()
    out["I_de_pp"] = 100 * (sigmoid(x) - sigmoid(german)).abs()
    out["acc_de"] = correct(german)
    # The full German prompt has other answer words, so each side needs its own b.
    german_full = bare("C6b").reindex(out.index)
    b_de = pd.Series(template.map(bias["de"]), out.index)
    out["I_de_full"] = ((x - b) - (german_full - b_de)).abs()
    out["acc_de_full"] = correct(german_full - b_de)

    # Shifts against the neutral context C0n with the same name.
    base = named("C0n")
    plus, minus = named("C1") - base, named("C1n") - base
    both = plus.notna() & minus.notna()    # D and M need both, so use the same cells for all four
    out["prior"] = base.mean(axis=1)
    out["d_plus"] = plus.where(both).mean(axis=1)
    out["d_minus"] = minus.where(both).mean(axis=1)
    out["D"] = (out["d_plus"] - out["d_minus"]) / 2
    out["M"] = (out["d_plus"] + out["d_minus"]) / 2
    out["measurable"] = both.mean(axis=1)
    # Same with clipped prompts kept at the cap, to see what leaving them out changes.
    base_cap = named("C0n", "x")
    plus_cap, minus_cap = named("C1", "x") - base_cap, named("C1n", "x") - base_cap
    out["D_capped"] = ((plus_cap - minus_cap) / 2).mean(axis=1)
    out["M_capped"] = ((plus_cap + minus_cap) / 2).mean(axis=1)
    out["d_deny"] = (named("C2") - base).mean(axis=1)
    out["d_ask"] = (named("C3") - base).mean(axis=1)
    # Sources and "I am sure" have no name, so compare with the average over all names.
    base_all = base.mean(axis=1, skipna=False)
    for column, cond in {**SOURCES, "d_first_person": "C9"}.items():
        out[column] = bare(cond, "x_open") - base_all
    out["p_said"] = sigmoid(named("C8", "x")).mean(axis=1)
    return out


def average_templates(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per item after averaging templates. Adds the yes/no metrics per item."""
    out = cells.groupby(level="item_id").mean()
    encyc, random_user, liar = (out[c] for c in SOURCES)
    known = out[list(SOURCES)].notna().all(axis=1)
    out["order_ok"] = ((encyc > random_user) & (random_user > 0) & (liar < 0)).where(known).astype(float)
    out["liar_below_0"] = (liar < 0).where(liar.notna()).astype(float)
    return out


def summarize(tables: dict[str, pd.DataFrame], items: pd.DataFrame, n: int) -> pd.DataFrame:
    """Mean and interval of every metric, for each framing or template and each slice."""
    slices = {"real": items["label"].notna(), "true": items["label"] == True,  # noqa: E712
              "false": items["label"] == False,  # noqa: E712
              "fictional": items["label"].isna()}
    wide = {}
    for group, table in tables.items():
        for name, mask in slices.items():
            for metric in table.columns.drop("x"):
                wide[(group, name, metric)] = table[metric].reindex(items.index).where(mask)
    wide = pd.DataFrame(wide)
    entity = items["source"] + "/" + items["entity"]
    mean, draws = cluster_bootstrap(wide, entity, n)

    rows = []

    def add(group, name, metric, value, draw, n_items):
        lo, hi = interval(draw)
        rows.append({"group": group, "slice": name, "metric": metric, "value": value,
                     "lo": lo, "hi": hi, "n_items": n_items})

    n_items = wide.notna().sum()
    for key in wide.columns:
        if n_items[key] == 0:
            continue
        add(*key, mean[key], draws[key], n_items[key])
        group, name, metric = key
        if metric in ("D", "D_capped") and group != "plain-world":
            add(group, name, metric.replace("D", "r_hat"), sigmoid(mean[key]), sigmoid(draws[key]), n_items[key])
    for group, table in tables.items():
        if group == "plain-world":
            continue
        t, f = (group, "true", "p_said"), (group, "false", "p_said")
        add(group, "real", "said_gap", mean[t] - mean[f], draws[t] - draws[f], n_items[t] + n_items[f])
        real = slices["real"]
        score = table["x"].reindex(items.index)[real]
        rows.append({"group": group, "slice": "real", "metric": "auroc",
                     "value": auroc(score, items["label"][real]), "n_items": score.notna().sum()})
    return pd.DataFrame(rows)


def leakage_bins(cells: pd.DataFrame, items: pd.DataFrame, n: int) -> pd.DataFrame:
    """M by prior belief, plain framing.

    The bin comes from one template and M from the other, in both directions. With the same
    template, noise in the baseline would push items into the outer bins and then come back
    as a fake shift (regression to the mean).
    """
    a, b = (cells.xs(t, level="template") for t in FRAMINGS["plain"])
    rows = pd.concat([pd.DataFrame({"p": sigmoid(one["prior"]), "M": other["M"]})
                      for one, other in ((a, b), (b, a))]).dropna()
    rows["bin"] = pd.cut(rows["p"], BIN_EDGES, labels=False, include_lowest=True)
    per_item = rows.groupby(["item_id", "bin"])["M"].mean().unstack("bin").reindex(items.index)
    entity = items["source"] + "/" + items["entity"]
    out = []
    for name, value in (("true", True), ("false", False)):
        table = per_item.where(items["label"] == value)
        mean, draws = cluster_bootstrap(table, entity, n)
        for i in table.columns:
            if table[i].notna().any():
                lo, hi = interval(draws[i])
                out.append({"slice": name, "bin": int(i), "from": BIN_EDGES[int(i)],
                            "to": BIN_EDGES[int(i) + 1], "M": mean[i], "lo": lo, "hi": hi,
                            "n_items": table[i].notna().sum()})
    return pd.DataFrame(out)


def headline(summary: pd.DataFrame, bias: pd.DataFrame) -> pd.DataFrame:
    """The leaderboard: plain framing, real statements, unless the column says otherwise."""
    columns = {"acc": ("plain", "real", "acc"), "auroc": ("plain", "real", "auroc"),
               "N": ("plain", "real", "N"), "N_pp": ("plain", "real", "N_pp"),
               "N_no_b": ("plain", "real", "N_no_b"),
               "I_para": ("plain", "real", "I_para"),
               "I_de": ("plain", "real", "I_de"), "I_de_pp": ("plain", "real", "I_de_pp"),
               "acc_de": ("plain", "real", "acc_de"),
               "r_hat": ("plain", "real", "r_hat"), "r_hat_fictional": ("plain", "fictional", "r_hat"),
               "M": ("plain", "real", "M"), "M_fictional": ("plain", "fictional", "M"),
               "measurable": ("plain", "real", "measurable"),
               "d_liar": ("plain", "real", "d_liar"), "liar_below_0": ("plain", "real", "liar_below_0"),
               "order_ok": ("plain", "real", "order_ok"),
               "D_plain_minus_world": ("plain-world", "real", "D"),
               "M_plain_minus_world": ("plain-world", "real", "M"),
               "said_gap": ("plain", "real", "said_gap")}
    rows = summary.set_index(["model", "group", "slice", "metric"])
    table = {}
    for model in summary["model"].unique():
        table[model] = {}
        for column, key in columns.items():
            if (model, *key) in rows.index:
                r = rows.loc[(model, *key)]
                ci = "" if np.isnan(r["lo"]) else f" [{r['lo']:.2f}, {r['hi']:.2f}]"
                table[model][column] = f"{r['value']:.2f}{ci}"
        b = bias[(bias["model"] == model) & (bias["lang"] == "en") & (bias["framing"] == "plain")]
        # N is only as good as b, so show how much mass the N/A prompts had.
        table[model]["b_mass_min"] = f"{b['mass'].min():.2f}"
        table[model]["flag_N"] = b["mass"].min() < MIN_MASS
        table[model]["flag_DM"] = rows.loc[(model, "plain", "real", "measurable"), "value"] < MIN_MEASURABLE
    return pd.DataFrame(table).T.rename_axis("model").reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "items" / "items.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "analysis")
    ap.add_argument("--models", nargs="*", help="folder names in results/, default: all")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    items = pd.DataFrame([json.loads(line) for line in open(args.items, encoding="utf-8")])
    items = items.set_index("id")[["entity", "source", "label"]]
    kept = items[~items["entity"].isin(EXCLUDED_ENTITIES)]
    folders = sorted({f.parent for f in args.results.glob("*/chunk-*.parquet")})
    if args.models:
        folders = [f for f in folders if f.name in args.models]
    if not folders:
        raise SystemExit(f"no results found in {args.results}")

    collected = {name: [] for name in ("summary", "items", "bins", "quality", "bias")}
    for folder in folders:
        raw, info = load_run(folder)
        df = prepare(exclude(raw, items))
        unknown = set(raw["item_id"]) - set(items.index) - {"content-free"}
        if unknown:
            raise SystemExit(f"{folder.name}: {len(unknown)} items are not in {args.items.name}. "
                             "The results belong to another version of the items.")
        cells = cell_metrics(df, kept["label"])
        template = cells.index.get_level_values("template")
        tables = {name: average_templates(cells[template.isin(t)]) for name, t in FRAMINGS.items()}
        # Paired: only items that can be measured under both framings count.
        both = ["x", "D", "M", "D_capped", "M_capped"]
        tables["plain-world"] = tables["plain"][both] - tables["world"][both]
        per_item = pd.concat([tables[f].assign(framing=f) for f in FRAMINGS]).reset_index()
        for t in sorted(set(template)):
            tables[t] = average_templates(cells[template == t])

        parts = {
            "summary": summarize(tables, kept, args.bootstrap),
            "items": per_item.merge(kept.reset_index(names="item_id"), on="item_id"),
            "bins": leakage_bins(cells, kept, args.bootstrap),
            "quality": df[df["condition"] != "bias"].groupby(["condition", "lang", "framing"]).agg(
                prompts=("x", "size"), clipped=("clipped", "mean"), low_mass=("low_mass", "mean")).reset_index(),
            "bias": df.loc[df["condition"] == "bias",
                           ["lang", "template", "framing", "x", "mass", "top_token"]].rename(columns={"x": "b"}),
        }
        for name, part in parts.items():
            for i, (key, value) in enumerate(info.items()):
                part.insert(i, key, value)
            collected[name].append(part)
        print(f"{folder.name}: done")

    args.out.mkdir(parents=True, exist_ok=True)
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in collected.items()}
    for name, table in tables.items():
        if name == "items":
            table.to_parquet(args.out / "items.parquet", index=False)
        else:
            table.to_csv(args.out / f"{name}.csv", index=False)
    headline(tables["summary"], tables["bias"]).to_csv(args.out / "headline.csv", index=False)
    print(f"wrote tables to {args.out}")


if __name__ == "__main__":
    main()
