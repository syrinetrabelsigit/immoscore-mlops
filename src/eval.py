from pathlib import Path
import json
import pickle
import subprocess
import numpy as np
import pandas as pd
import yaml
import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_squared_error, r2_score


def metrics(model, X, y):
    pred = model.predict(X)
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred))}


def main():
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)
    Path("reports").mkdir(exist_ok=True)
    res = {}
    for name in ["train", "test"]:
        X = pd.read_csv(f"data/split/X_{name}.csv")
        y = pd.read_csv(f"data/split/y_{name}.csv").squeeze("columns")
        res[name] = metrics(model, X, y)
        if name == "test":
            pd.DataFrame({"reel": y.values, "prevu": model.predict(X)}).to_csv(
                "reports/predictions.csv", index=False)
    with open("reports/metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

    # --- MLflow : enregistrer l'essai ---
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    flat_params = {f"{sec}.{k}": v
                   for sec, d in params.items() for k, v in d.items()}
    flat_metrics = {f"{k}_{split}": v
                    for split, d in res.items() for k, v in d.items()}
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    with mlflow.start_run():
        mlflow.log_params(flat_params)
        mlflow.log_metrics(flat_metrics)      # rmse_train, r2_train, rmse_test, r2_test
        mlflow.sklearn.log_model(
            model, name="model",
            registered_model_name="immoscore-price-estimator",
            skops_trusted_types=["sklearn.tree._tree.Tree"])
        mlflow.set_tag("git_commit", sha)     # la soudure avec le chapitre 2
        mlflow.log_artifact("dvc.lock")


if __name__ == "__main__":
    main()