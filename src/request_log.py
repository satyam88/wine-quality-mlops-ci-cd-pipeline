# Read the wines out of the logged requests. Used by the inference logger and by monitor.py.
# The model's address is public: a browser, a bot or a wrong request is logged too, and must be skipped.
import pandas as pd


def wine_rows(records, features):
    """All wines in the valid requests, one row per wine, in the order they came."""
    batches = []
    for record in records:
        try:
            if record["type"].endswith("request"):
                split = record["body"]["dataframe_split"]
                batches.append(pd.DataFrame(split["data"], columns=split["columns"])[features].astype(float))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue                     # not a wine request
    return pd.concat(batches, ignore_index=True) if batches else pd.DataFrame(columns=features)


def predictions(records):
    """All answers of the model (0 or 1), in the order they were given."""
    answers = []
    for record in records:
        body = record.get("body")
        if isinstance(body, dict) and isinstance(body.get("predictions"), list):
            answers.extend(body["predictions"])
    return answers
