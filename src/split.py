# Stage 4: data split. 60% to train, 20% to compare the models (validation), 20% for one final test.
#     python src/split.py        -> data/train.csv, data/validation.csv, data/test.csv
import pandas as pd
from sklearn.model_selection import train_test_split

from common import FEATURES, TEST, TRAIN, VALIDATION, summary
from data import TARGET


def main():
    df = pd.read_csv(FEATURES)
    # stratify keeps the share of good wines equal in all three parts
    rest, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])
    train, validation = train_test_split(rest, test_size=0.25, random_state=42, stratify=rest[TARGET])
    lines = ["### Data split", "", "| Part | Wines | Good | Used for |", "|---|---|---|---|"]
    for name, part, path, use in [("train", train, TRAIN, "fitting the models"),
                                  ("validation", validation, VALIDATION, "comparing the models"),
                                  ("test", test, TEST, "one final test of the best model")]:
        part.to_csv(path, index=False)
        lines.append(f"| {name} | {len(part)} | {part[TARGET].mean():.1%} | {use} |")
    summary("\n".join(lines))


if __name__ == "__main__":
    main()
