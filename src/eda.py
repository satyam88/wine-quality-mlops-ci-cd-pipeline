# Stage 1: EDA (exploratory data analysis). Look at the raw data before changing it.
#     python src/eda.py        -> reports/eda.png
import os

import matplotlib
matplotlib.use("Agg")                    # draw to a file, no window
import matplotlib.pyplot as plt
import pandas as pd

from common import summary
from data import RAW, download


def main():
    download()
    df = pd.read_csv(RAW)
    good = (df["quality"] >= 7).astype(int)
    link = df.drop(columns=["quality"]).corrwith(good).sort_values()

    summary("### EDA: the raw data\n\n| Check | Result |\n|---|---|\n"
            f"| Rows, columns | {df.shape[0]}, {df.shape[1]} |\n"
            f"| Missing values | {int(df.isna().sum().sum())} |\n"
            f"| Duplicate rows | {int(df.duplicated().sum())} |\n"
            f"| Good wines (quality 7 or higher) | {good.mean():.1%} |\n"
            f"| Strongest link with good wine | {link.index[-1]} ({link.iloc[-1]:+.2f}) |\n"
            f"| Strongest link with other wine | {link.index[0]} ({link.iloc[0]:+.2f}) |")

    os.makedirs("reports", exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    df["quality"].value_counts().sort_index().plot.bar(ax=left, color="#7B241C", rot=0)
    left.set(title="How many wines per quality score", xlabel="quality", ylabel="wines")
    link.plot.barh(ax=right, color=["#2E8B57" if v > 0 else "#B03A2E" for v in link])
    right.set(title="Link with good wine (correlation)")
    fig.tight_layout()
    fig.savefig("reports/eda.png", dpi=120)
    print("Saved reports/eda.png")


if __name__ == "__main__":
    main()
