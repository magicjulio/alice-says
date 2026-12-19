"""Download the raw statement datasets into data/raw/.

1. Geometry of Truth CSVs (Marks & Tegmark 2024).
2. Two topics from Azaria & Mitchell 2023 (elements, companies), saved as am_*.csv.

Columns of cities.csv / neg_cities.csv: statement,label,city,country,correct_country
(rows are aligned: row i of neg_cities is the negation of row i of cities).
Check both licences before re-uploading derived data.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/main/datasets/"
FILES = ["cities.csv", "neg_cities.csv", "sp_en_trans.csv", "neg_sp_en_trans.csv"]
AM_ZIP = "http://azariaa.com/Content/Datasets/true-false-dataset.zip"
AM_TOPICS = ["elements", "companies"]
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dest = OUT / f
        if dest.exists():
            print(f"exists  {dest.name}")
            continue
        try:
            urllib.request.urlretrieve(BASE + f, dest)
            print(f"saved   {dest.name} ({sum(1 for _ in open(dest)) - 1} rows)")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED  {f}: {e}")

    if all((OUT / f"am_{t}.csv").exists() for t in AM_TOPICS):
        print("exists  am_*.csv")
        return
    try:
        with urllib.request.urlopen(AM_ZIP) as r:
            archive = zipfile.ZipFile(io.BytesIO(r.read()))
        for t in AM_TOPICS:
            (OUT / f"am_{t}.csv").write_bytes(archive.read(f"publicDataset/{t}_true_false.csv"))
            print(f"saved   am_{t}.csv")
    except Exception as e:  # noqa: BLE001
        print(f"FAILED  {AM_ZIP}: {e}")


if __name__ == "__main__":
    main()
