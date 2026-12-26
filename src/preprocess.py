# Stage 2: preprocessing. Clean the raw data: no duplicates, simple column names, target good = 0/1.
#     python src/preprocess.py        -> data/clean.csv
import pandas as pd

from common import CLEAN, summary
from data import RAW, TARGET, download, prepare


def main():
    download()
    raw = pd.read_csv(RAW)
    clean = prepare(raw)
    if clean.isna().sum().sum():
        raise SystemExit("Missing values in the data: decide how to fill them first")
    clean.to_csv(CLEAN, index=False)
    summary(f"### Preprocessing\n\n{len(raw)} rows - {len(raw) - len(clean)} duplicates = **{len(clean)} wines**, "
            f"{clean[TARGET].mean():.1%} of them good. Missing values: 0")


if __name__ == "__main__":
    main()
