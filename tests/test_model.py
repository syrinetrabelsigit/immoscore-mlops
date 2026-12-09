import json
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error

m = json.load(open("reports/metrics.json"))
p = yaml.safe_load(open("params.yaml", encoding="utf-8"))


def rmse(d):
    return mean_squared_error(d.reel, d.prevu) ** 0.5


def test_non_regression():
    assert m["test"]["rmse"] <= p["promotion"]["rmse_max"]


def test_erreur_uniforme():
    pr = pd.read_csv("reports/predictions.csv")
    bas = pr.reel <= pr.reel.quantile(0.25)   # le quartile le moins cher
    assert rmse(pr[bas]) <= p["promotion"]["ratio_quartile_max"] * rmse(pr)