from pathlib import Path
import pickle
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


def build_model(p):
    if p["model"] == "foret_aleatoire":
        return RandomForestRegressor(random_state=p["seed"])
    return LinearRegression()


def main():
    p = yaml.safe_load(open("params.yaml", encoding="utf-8"))["train"]
    X_train = pd.read_csv("data/split/X_train.csv")
    y_train = pd.read_csv("data/split/y_train.csv").squeeze("columns")
    model = build_model(p)
    model.fit(X_train, y_train)
    Path("models").mkdir(exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Modèle sauvegardé :", p["model"])


if __name__ == "__main__":
    main()