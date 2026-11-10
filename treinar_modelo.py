"""
Treina o Random Forest com a base Crop Recommendation (Kaggle, atharvaingle)
e salva os arquivos usados pelo app.py.

Colunas esperadas: N, P, K, temperature, humidity, ph, rainfall, label

Uso:
    python treinar_modelo.py
    python treinar_modelo.py --base data/Crop_recommendation.csv

Saídas:
    models/scaler.joblib
    models/modelo_random_forest.pkl
    models/metricas.txt
"""
import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]  # mesma ordem do app.py
SEED = 42


def novo_rf():
    return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                  n_jobs=-1, random_state=SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/Crop_recommendation.csv")
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)
    relatorio = []

    def log(msg=""):
        print(msg)
        relatorio.append(str(msg))

    # 1. Carregar e conferir
    df = pd.read_csv(args.base)
    faltando = [c for c in FEATURES + ["label"] if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes em {args.base}: {faltando}. Encontradas: {list(df.columns)}")
    df = df[FEATURES + ["label"]]
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    antes = len(df)
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    log(f"Base: {args.base} | linhas: {antes} -> {len(df)} após limpeza | culturas: {df['label'].nunique()}")
    log("\nAmostras por cultura:\n" + df["label"].value_counts().to_string())
    log("\nFaixa de valores (min | max):")
    for f in FEATURES:
        log(f"  {f:12s} {df[f].min():8.2f} | {df[f].max():8.2f}")

    # 2. Avaliação com holdout estratificado
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[FEATURES], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED)
    sc = StandardScaler().fit(X_tr)
    rf = novo_rf().fit(sc.transform(X_tr), y_tr)
    pred = rf.predict(sc.transform(X_te))
    log(f"\nAcurácia (teste 20%): {accuracy_score(y_te, pred):.4f} | F1 macro: {f1_score(y_te, pred, average='macro'):.4f}")
    log("\n" + classification_report(y_te, pred, digits=3))

    # 3. Validação cruzada (scaler dentro do fold, sem vazamento)
    from sklearn.pipeline import make_pipeline
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(make_pipeline(StandardScaler(), novo_rf()),
                             df[FEATURES], df["label"], cv=cv, scoring="accuracy", n_jobs=-1)
    log(f"Validação cruzada 5-fold: {scores.mean():.4f} ± {scores.std():.4f}")

    # 4. Treino final com todos os dados e salvar
    scaler = StandardScaler().fit(df[FEATURES])
    modelo = novo_rf().fit(scaler.transform(df[FEATURES]), df["label"])
    joblib.dump(scaler, "models/scaler.joblib")
    joblib.dump(modelo, "models/modelo_random_forest.pkl")
    log("\nSalvos: models/scaler.joblib e models/modelo_random_forest.pkl")

    imp = pd.Series(modelo.feature_importances_, index=FEATURES).sort_values(ascending=False)
    log("\nImportância das variáveis:\n" + imp.round(4).to_string())

    with open("models/metricas.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(relatorio))


if __name__ == "__main__":
    main()
