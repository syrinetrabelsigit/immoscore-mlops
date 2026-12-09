import pandas as pd

X = pd.read_csv("data/split/X_test.csv")
y = pd.read_csv("data/split/y_test.csv").squeeze("columns")


def test_colonnes_attendues():
    assert "GrLivArea" in X.columns


def test_aucune_valeur_manquante():
    assert X.isna().sum().sum() == 0


def test_aucun_prix_negatif():
    assert (y >= 0).all()