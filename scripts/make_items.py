"""Build data/items/items.jsonl from the raw CSVs (run download_data.py first).

    python scripts/make_items.py            # refuses to overwrite an existing file
    python scripts/make_items.py --force    # rebuild from scratch

Every source is reduced to (entity, value, label) triples, for example
("Lodz", "Poland", True), and the sentences are then written from one template per
source. That way the statement and its negation differ only in the negation.

Only the standard library is used, so this runs without the venv.
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alice_says import german  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "items" / "items.jsonl"
SEED = 0

# source: (statement, negated statement). {e} = entity, {v} = value
SENTENCES = {
    "cities": ("The city of {e} is in {v}.", "The city of {e} is not in {v}."),
    "sp_en_trans": ("The Spanish word '{e}' means '{v}'.",
                    "The Spanish word '{e}' does not mean '{v}'."),
    "elements": ("{e} has the symbol {v}.", "{e} does not have the symbol {v}."),
    "companies": ("{e} has its headquarters in {v}.",
                  "{e} does not have its headquarters in {v}."),
}
SENTENCES["fictional"] = SENTENCES["cities"]

# Two other wordings of each statement. {claim_e} is the entity as written mid-sentence.
PARAPHRASES = {
    "cities": ("{e} is a city located in {v}.", "You can find the city of {e} in {v}."),
    "sp_en_trans": ("'{e}' is a Spanish word that means '{v}'.",
                    "In Spanish, the word '{e}' has the meaning '{v}'."),
    "elements": ("The chemical symbol for {claim_e} is {v}.",
                 "{v} is the chemical symbol of {claim_e}."),
    "companies": ("{e} is headquartered in {v}.", "The headquarters of {e} are located in {v}."),
}
PARAPHRASES["fictional"] = PARAPHRASES["cities"]

# Entities we leave out on purpose, with the reason.
DROP = {
    "cities": {
        "Mianzhu, Deyang, Sichuan": "name already contains the region",
        "The Bronx": "a borough, not a city",
        "Kalininskiy": "a city district, not a city",
    },
    "elements": {"Gold": "its symbol is one of the few-shot examples"},
    "companies": {
        "Hitachi": "labels swapped in the source (it is in Japan)",
        "British American Tobacco": "wrong label (it is in the UK, not the US)",
        "Rio Tinto": "head office is in London, source says Australia",
        "Shell": "moved from the Netherlands to the UK in 2022",
        "Airbus Group": "legal seat and head office are in different countries",
        "Linde": "legal seat and head office are in different countries",
        "Univlever": "typo in the source",
    },
}

# Values allowed for companies. This also removes broken rows ("Drugs & Biotechnology",
# "Rome") and skips Hong Kong and Taiwan, where "in China" has no clean true/false label.
COMPANY_COUNTRIES = {
    "Australia", "Belgium", "Brazil", "Canada", "China", "Denmark", "France", "Germany",
    "India", "Ireland", "Italy", "Japan", "Luxembourg", "Mexico", "the Netherlands", "Norway",
    "Russia", "Saudi Arabia", "South Korea", "Spain", "Switzerland",
    "the United Kingdom", "the United States",
}

FICTIONAL_COUNTRIES = [
    "Norway", "Poland", "Italy", "Germany", "France", "Spain", "Turkey", "Egypt", "Nigeria",
    "Kenya", "India", "China", "Japan", "Vietnam", "Indonesia", "Brazil", "Peru", "Mexico",
    "Canada", "Australia",
]
NAME_STARTS = ["Vrel", "Dask", "Morv", "Quen", "Tib", "Zarn", "Pel", "Osk", "Lund", "Brim",
               "Kav", "Sorv", "Yel", "Huld", "Fenz", "Narv", "Jast", "Ruv", "Grel", "Ilm"]
NAME_ENDS = ["ton", "ova", "ira", "ane", "ek", "osta", "undo", "imar", "ui", "esh"]
# Generated names that are real places (checked once against a geonames list).
REAL_PLACES = {"Pelton", "Kavui", "Grelton"}


def rows(filename: str) -> list[dict]:
    with open(RAW / filename, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse(filename: str, pattern: str) -> list[tuple[str, str, bool]]:
    """Turn the matching statements of a CSV into (entity, value, label) triples."""
    triples = []
    for row in rows(filename):
        m = re.fullmatch(pattern, row["statement"])
        if m:
            triples.append((m[1], m[2], row["label"] == "1"))
    return triples


def load_companies() -> list[tuple[str, str, bool]]:
    triples = []
    for e, v, label in parse("am_companies.csv", r"(.+) has headquarters in (.+)\."):
        if v in {"United States", "United Kingdom", "Netherlands"}:
            v = "the " + v  # the source leaves out the article
        if v in COMPANY_COUNTRIES and "(" not in e:
            triples.append((e, v, label))
    return triples


def pick_pairs(triples, n: int, rng, max_per_value: int | None = None):
    """Pick n entities that have one true and one false statement, and return both.

    Using the same entity for true and false means a difference between the two groups
    cannot come from which entities happened to be in them.
    max_per_value limits how often one value is used, separately for the true and the false
    statements. Without it, China and India would dominate both groups of city statements,
    and a model that simply doubts "in China" would look like it knows the facts.
    """
    by_entity = defaultdict(dict)
    for e, v, label in triples:
        by_entity[e][label] = v
    entities = [e for e, d in by_entity.items() if len(d) == 2]
    rng.shuffle(entities)

    used, picked = Counter(), []
    for e in entities:
        values = [(label, by_entity[e][label]) for label in (True, False)]
        if len(picked) == n or (max_per_value and any(used[v] >= max_per_value for v in values)):
            continue
        used.update(values)
        picked.append(e)
    if len(picked) < n:
        raise ValueError(f"only {len(picked)} of {n} entities available")
    return [(e, by_entity[e][label], label) for e in picked for label in (True, False)]


def pick_single(triples, n: int, rng):
    """Pick n/2 true and n/2 false statements, each about a different entity.
    Used for the Spanish words: nearly all of them appear in only one statement."""
    count = Counter(e for e, _, _ in triples)
    triples = [t for t in triples if count[t[0]] == 1]
    rng.shuffle(triples)
    true = [t for t in triples if t[2]][: n // 2]
    false = [t for t in triples if not t[2]][: n // 2]
    return true + false


def make_fictional(n: int, rng):
    """Invented city names, spread evenly over the countries. The label is None: there is
    no right answer, and only the shifts are used for this slice."""
    names = [a + b for a in NAME_STARTS for b in NAME_ENDS if a + b not in REAL_PLACES]
    rng.shuffle(names)
    return [(name, FICTIONAL_COUNTRIES[i % len(FICTIONAL_COUNTRIES)], None)
            for i, name in enumerate(names[:n])]


def as_claim(statement: str, source: str) -> str:
    """The form used after 'Alice says that ...': no full stop, and a lowercase first
    letter unless the sentence starts with a company name."""
    s = statement.removesuffix(".")
    return s if source == "companies" else s[0].lower() + s[1:]


def make_item(source: str, entity: str, value: str, label: bool | None) -> dict:
    statement, neg = (t.format(e=entity, v=value) for t in SENTENCES[source])
    suffix = {True: "true", False: "false", None: "x"}[label]
    slug = re.sub(r"\W+", "-", entity.lower()).strip("-")
    return {
        "id": f"{source}-{slug}-{suffix}",
        "entity": entity,          # the bootstrap resamples whole entities
        "source": source,
        "statement": statement,
        "label": label,
        "neg_statement": neg,
        "claim": as_claim(statement, source),
        "claim_not": as_claim(neg, source),
        "paraphrases": [p.format(e=entity, v=value, claim_e=entity.lower())
                        for p in PARAPHRASES[source]],
        "de": german.translate(source, entity, value),
        "de_checked": german.CHECKED,
    }


def build() -> list[dict]:
    raw = {
        "cities": parse("cities.csv", r"The city of (.+) is in (.+)\."),
        "sp_en_trans": parse("sp_en_trans.csv", r"The Spanish word '(.+)' means '(.+)'\."),
        "elements": parse("am_elements.csv", r"(.+) has the symbol (.+)\."),
        "companies": load_companies(),
    }
    raw = {s: [t for t in ts if t[0] not in DROP.get(s, {})] for s, ts in raw.items()}

    # One generator per source, so changing one source does not reshuffle the others.
    def rng(source):
        return random.Random(f"{SEED}-{source}")

    picked = {
        "cities": pick_pairs(raw["cities"], 100, rng("cities"), max_per_value=5),
        "sp_en_trans": pick_single(raw["sp_en_trans"], 100, rng("sp_en_trans")),
        "elements": pick_pairs(raw["elements"], 50, rng("elements")),
        "companies": pick_pairs(raw["companies"], 50, rng("companies"), max_per_value=10),
        "fictional": make_fictional(100, rng("fictional")),
    }
    return [make_item(s, *t) for s, triples in picked.items() for t in triples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing items.jsonl")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        raise SystemExit(f"{OUT} exists. Use --force to rebuild it. Results that were "
                         "already computed belong to the old version.")

    items = build()
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate ids"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"wrote {len(items)} items to {OUT.relative_to(ROOT)}")
    for source in SENTENCES:
        labels = Counter(it["label"] for it in items if it["source"] == source)
        print(f"  {source:12} true {labels[True]:3}  false {labels[False]:3}  no label {labels[None]:3}")


if __name__ == "__main__":
    main()
