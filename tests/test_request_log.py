# Tests for src/request_log.py: a wrong request must never stop the drift check
from request_log import predictions, wine_rows

FEATURES = ["alcohol", "pH"]
GOOD = {"type": "org.kubeflow.serving.inference.request",
        "body": {"dataframe_split": {"columns": ["pH", "alcohol"], "data": [[3.3, 9.5], [3.1, 12.0]]}}}


def request(body):
    return {"type": GOOD["type"], "body": body}


def test_reads_every_wine():
    rows = wine_rows([GOOD, GOOD], FEATURES)
    assert list(rows.columns) == FEATURES and len(rows) == 4


def test_skips_wrong_requests():
    wrong = [request(None), request([]), request("hello"), request({"dataframe_split": None}),
             request({"dataframe_split": {"columns": ["pH"], "data": [[3.3]]}}),
             request({"dataframe_split": {"columns": ["pH", "alcohol"], "data": [["a", "b"]]}}),
             {"type": None, "body": None}]
    assert len(wine_rows(wrong + [GOOD], FEATURES)) == 2
    assert wine_rows(wrong, FEATURES).empty


def test_reads_the_answers():
    answer = {"type": "org.kubeflow.serving.inference.response", "body": {"predictions": [0, 1]}}
    assert predictions([answer, request(None), {"type": None, "body": {"error": "bad request"}}]) == [0, 1]
