"""
Treina o Random Forest com DUAS bases do Kaggle e salva os arquivos que o app.py usa.

Base 1 (atharvaingle): Crop Recommendation Dataset
    colunas: N, P, K, temperature, humidity, ph, rainfall, label
Base 2 (sanchitagholap): Crop and Fertilizer Dataset for Western Maharashtra
    colunas esperadas (nomes podem variar, o script tenta mapear):
    District_Name, Soil_color, Nitrogen, Phosphorus, Potassium, pH, Rainfall, Temperature, Crop, Fertilizer

Uso:
    python treinar_modelo.py
    python treinar_modelo.py --base1 data/Crop_recommendation.csv --base2 data/Crop_Fertilizer_Maharashtra.csv

Saídas:
    models/scaler.joblib
    models/modelo_random_forest.pkl
    models/metricas.txt
    data/dados_combinados.csv        (o app usa este arquivo no radar de comparação)
"""
import argparse
import glob
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]  # mesma ordem do app.py
MIN_AMOSTRAS_POR_CULTURA = 20
SEED = 42

# Nome da cultura na base 2 -> nome padronizado (o mesmo da base 1, quando existir equivalente)
MAPA_CULTURAS = {
    "maize": "maize", "corn": "maize",
    "rice": "rice", "paddy": "rice",
    "cotton": "cotton",
    "grapes": "grapes", "grape": "grapes",
    "tur": "pigeonpeas", "arhar": "pigeonpeas", "pigeonpeas": "pigeonpeas",
    "moong": "mungbean", "mungbean": "mungbean",
    "urad": "blackgram", "blackgram": "blackgram",
    "gram": "chickpea", "chickpea": "chickpea", "chana": "chickpea",
    "masoor": "lentil", "lentil": "lentil",
    "jowar": "sorghum", "sorghum": "sorghum",
    "soybean": "soybean", "soyabean": "soybean",
    "groundnut": "groundnut",
    "sugarcane": "sugarcane",
    "wheat": "wheat",
    "ginger": "ginger",
    "turmeric": "turmeric",
    "pomegranate": "pomegranate", "banana": "banana", "mango": "mango", "orange": "orange",
}

# nomes possíveis de coluna (minúsculos, sem espaços/underscores) -> nome padrão
ALIASES = {
    "N": ["n", "nitrogen"],
    "P": ["p", "phosphorus", "phosphorous"],
    "K": ["k", "potassium"],
    "temperature": ["temperature", "temp"],
    "humidity": ["humidity", "hum"],
    "ph": ["ph", "phvalue"],
    "rainfall": ["rainfall", "rain"],
    "label": ["label", "crop", "cropname"],
}


def _chave(nome):
    return str(nome).lower().replace("_", "").replace(" ", "")


def padronizar_colunas(df):
    renomear = {}
    for padrao, opcoes in ALIASES.items():
        for col in df.columns:
            if _chave(col) in opcoes and padrao not in renomear.values():
                renomear[col] = padrao
                break
    df = df.rename(columns=renomear)
    for f in FEATURES:
        if f not in df.columns:
            df[f] = np.nan  # ex.: umidade não existe na base 2
    return df[FEATURES + ["label"]]


def ler_csv(caminho):
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(caminho, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Não consegui ler {caminho}")


def achar_base2(base1):
    candidatos = [c for c in glob.glob("data/*.csv")
                  if os.path.abspath(c) != os.path.abspath(base1) and "combinad" not in c.lower()]
    if not candidatos:
        raise FileNotFoundError(
            "Base 2 não encontrada. Baixe o CSV de Western Maharashtra, coloque em data/ "
            "ou informe com --base2 caminho.csv")
    return candidatos[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base1", default="data/Crop_recommendation.csv")
    ap.add_argument("--base2", default=None)
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    relatorio = []

    def log(msg=""):
        print(msg)
        relatorio.append(str(msg))

    # ── 1. Carregar ──────────────────────────────────────────
    base2_path = args.base2 or achar_base2(args.base1)
    raw1, raw2 = ler_csv(args.base1), ler_csv(base2_path)
    log(f"Base 1: {args.base1}  {raw1.shape}  colunas: {list(raw1.columns)}")
    log(f"Base 2: {base2_path}  {raw2.shape}  colunas: {list(raw2.columns)}")

    d1, d2 = padronizar_colunas(raw1), padronizar_colunas(raw2)
    d1["fonte"], d2["fonte"] = "base1", "base2"
    for d in (d1, d2):
        d["label"] = d["label"].astype(str).str.strip().str.lower()
    d2["label"] = d2["label"].map(lambda x: MAPA_CULTURAS.get(x, x))

    novas = sorted(set(d2["label"]) - set(d1["label"]))
    log(f"\nCulturas só da base 2 (novas no modelo): {novas}")
    log("Se algum nome for sinônimo de cultura da base 1, ajuste MAPA_CULTURAS.")

    # ── 2. Conferir compatibilidade de escala ────────────────
    log("\nMediana por variável (base1 | base2):")
    for f in FEATURES:
        m1, m2 = d1[f].median(), d2[f].median()
        aviso = ""
        if pd.notna(m1) and pd.notna(m2) and min(m1, m2) > 0 and max(m1, m2) / min(m1, m2) > 3:
            aviso = "  <-- ESCALAS MUITO DIFERENTES: verifique as unidades!"
        log(f"  {f:12s} {m1:10.2f} | {m2:10.2f}{aviso}")

    # ── 3. Umidade ausente na base 2 → mediana da mesma cultura na base 1 ─
    med_cultura = d1.groupby("label")["humidity"].median()
    med_global = d1["humidity"].median()
    falta = d2["humidity"].isna()
    d2.loc[falta, "humidity"] = d2.loc[falta, "label"].map(med_cultura).fillna(med_global)
    log(f"\nUmidade imputada em {int(falta.sum())} linhas da base 2 "
        f"(mediana da cultura na base 1; senão, mediana global {med_global:.1f}%).")

    # ── 4. Unir e limpar ─────────────────────────────────────
    df = pd.concat([d1, d2], ignore_index=True)
    antes = len(df)
    df = df.dropna(subset=FEATURES + ["label"]).drop_duplicates(subset=FEATURES + ["label"])
    contagem = df["label"].value_counts()
    raras = contagem[contagem < MIN_AMOSTRAS_POR_CULTURA].index.tolist()
    df = df[~df["label"].isin(raras)].reset_index(drop=True)
    log(f"\nLinhas: {antes} -> {len(df)} após limpeza. Culturas removidas por poucas amostras: {raras}")
    log(f"Total: {df['label'].nunique()} culturas.")
    df.to_csv("data/dados_combinados.csv", index=False)

    # ── 5. Avaliação (holdout estratificado) ─────────────────
    estrato = df["label"]
    tr, te = train_test_split(df.index, test_size=0.2, stratify=estrato, random_state=SEED)

    def novo_rf():
        return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                      n_jobs=-1, random_state=SEED)

    sc = StandardScaler().fit(df.loc[tr, FEATURES])
    rf = novo_rf().fit(sc.transform(df.loc[tr, FEATURES]), df.loc[tr, "label"])
    pred = rf.predict(sc.transform(df.loc[te, FEATURES]))
    y_te = df.loc[te, "label"]
    log("\n=== Modelo combinado (base 1 + base 2) ===")
    log(f"Acurácia: {accuracy_score(y_te, pred):.4f} | F1 macro: {f1_score(y_te, pred, average='macro'):.4f}")
    for fonte in ("base1", "base2"):
        m = (df.loc[te, "fonte"] == fonte).values
        if m.sum():
            log(f"  só linhas de {fonte}: acurácia {accuracy_score(y_te[m], pred[m]):.4f} ({int(m.sum())} amostras)")

    # Comparação: modelo treinado só com a base 1, testado nas mesmas linhas da base 1
    tr1 = [i for i in tr if df.at[i, "fonte"] == "base1"]
    te1 = [i for i in te if df.at[i, "fonte"] == "base1"]
    sc1 = StandardScaler().fit(df.loc[tr1, FEATURES])
    rf1 = novo_rf().fit(sc1.transform(df.loc[tr1, FEATURES]), df.loc[tr1, "label"])
    p1 = rf1.predict(sc1.transform(df.loc[te1, FEATURES]))
    log(f"\nReferência (treino só base 1) nas mesmas linhas da base 1: "
        f"acurácia {accuracy_score(df.loc[te1, 'label'], p1):.4f}")
    log("Se o modelo combinado ficou muito abaixo da referência na base 1, as bases estão pouco compatíveis.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(novo_rf(), StandardScaler().fit_transform(df[FEATURES]),
                             df["label"], cv=cv, scoring="accuracy", n_jobs=-1)
    log(f"\nValidação cruzada 5-fold (combinado): {scores.mean():.4f} ± {scores.std():.4f}")

    # ── 6. Treino final com todos os dados e salvar ──────────
    scaler = StandardScaler().fit(df[FEATURES])
    X = scaler.transform(df[FEATURES])
    modelo = novo_rf().fit(X, df["label"])
    joblib.dump(scaler, "models/scaler.joblib")
    joblib.dump(modelo, "models/modelo_random_forest.pkl")
    log("\nSalvos: models/scaler.joblib e models/modelo_random_forest.pkl")

    imp = pd.Series(modelo.feature_importances_, index=FEATURES).sort_values(ascending=False)
    log("\nImportância das variáveis:\n" + imp.round(4).to_string())

    with open("models/metricas.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(relatorio))


if __name__ == "__main__":
    main()
