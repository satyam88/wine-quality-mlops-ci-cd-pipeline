# Stage 3: feature engineering. Make three new columns from the 11 measurements.
#     python src/features.py        -> data/features.csv
# train.py puts add_features() INSIDE the model, so a live request with the 11 measurements
# gets exactly the same new columns as the training data.
import pandas as pd

NEW_FEATURES = ["free_sulfur_ratio", "acid_ratio", "alcohol_x_sulphates"]


def add_features(df):
    df = df.copy()
    df["free_sulfur_ratio"] = df["free_sulfur_dioxide"] / df["total_sulfur_dioxide"].clip(lower=1)
    df["acid_ratio"] = df["fixed_acidity"] / df["volatile_acidity"].clip(lower=0.01)
    df["alcohol_x_sulphates"] = df["alcohol"] * df["sulphates"]
    return df


def main():
    from common import CLEAN, FEATURES, summary
    from data import TARGET

    clean = pd.read_csv(CLEAN)
    target = clean.pop(TARGET)
    df = add_features(clean)
    link = df.corrwith(target)
    df[TARGET] = target
    df.to_csv(FEATURES, index=False)
    rows = "\n".join(f"| {c} | {link[c]:+.2f} |" for c in NEW_FEATURES)
    summary(f"### Feature engineering\n\n{clean.shape[1]} measurements + {len(NEW_FEATURES)} new = **{df.shape[1] - 1} features**\n\n"
            f"| New feature | Link with good wine |\n|---|---|\n{rows}\n| alcohol (best single measurement) | {link['alcohol']:+.2f} |")


if __name__ == "__main__":
    main()
