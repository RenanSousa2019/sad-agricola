import os

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─────────────────────────────────────────────────────────────
# Configuração da página
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SAD Agrícola | Recomendação de Culturas",
    page_icon="🌱",
    layout="wide",
)

# Paleta (sem vermelho): solo escuro, verde-folha, trigo e água
VERDE = "#7bd88f"
TRIGO = "#e5c07b"
AGUA = "#6cb7e8"
LILAS = "#b79cf0"
FUNDO_CARD = "#16211b"
BORDA = "#27382e"
TEXTO_SUAVE = "#9db3a5"

# ─────────────────────────────────────────────────────────────
# CSS
# O vermelho dos sliders vem do tema do Streamlit (primaryColor).
# Para removê-lo de forma definitiva, crie .streamlit/config.toml
# (conteúdo no final deste arquivo). O CSS abaixo reforça o visual.
# ─────────────────────────────────────────────────────────────
st.markdown(
    f"""
<style>
.block-container {{ padding-top: 1.5rem; max-width: 1500px; }}

.hero {{
    background: radial-gradient(1200px 300px at 0% 0%, #1f3a2a 0%, #0e1512 70%);
    border: 1px solid {BORDA};
    border-left: 6px solid {VERDE};
    border-radius: 14px;
    padding: 24px 30px;
    margin-bottom: 22px;
}}
.hero h1 {{ font-size: 30px; font-weight: 800; margin: 0 0 4px 0; color: #f1f7f3; }}
.hero p  {{ font-size: 16px; margin: 0; color: {TEXTO_SUAVE}; }}
.hero .tags span {{
    display: inline-block; margin: 12px 8px 0 0; padding: 4px 12px;
    border-radius: 999px; font-size: 13px; font-weight: 600;
    background: rgba(123,216,143,.12); color: {VERDE}; border: 1px solid rgba(123,216,143,.35);
}}

.sec-title {{ font-size: 18px; font-weight: 700; color: {VERDE}; margin: 0 0 4px 0; }}
.sec-sub   {{ font-size: 14px; color: {TEXTO_SUAVE}; margin: 0 0 10px 0; }}

/* Sliders: verde no lugar do vermelho padrão */
div[data-baseweb="slider"] div[role="slider"] {{
    background-color: {VERDE} !important;
    border: 3px solid #0e1512 !important;
    box-shadow: 0 0 10px rgba(123,216,143,.6) !important;
}}
div[data-baseweb="slider"] > div > div > div:first-child {{
    background: linear-gradient(90deg, #2f8f4e, {VERDE}) !important;
}}
div[data-testid="stSliderThumbValue"], div[data-testid="stSliderTickBarMin"],
div[data-testid="stSliderTickBarMax"] {{ color: {VERDE} !important; }}

/* Pódio */
.podio {{ display: grid; grid-template-columns: 1.25fr 1fr 1fr; gap: 14px; margin: 6px 0 4px 0; }}
.pcard {{
    border-radius: 14px; padding: 18px 20px; color: #fff; position: relative;
    border: 1px solid rgba(255,255,255,.18); box-shadow: 0 8px 20px rgba(0,0,0,.35);
}}
.pcard.p1 {{ background: linear-gradient(145deg, #14532d, #1f7a45); border-color: {VERDE}; }}
.pcard.p2 {{ background: linear-gradient(145deg, #173b63, #1f5f9a); border-color: {AGUA}; }}
.pcard.p3 {{ background: linear-gradient(145deg, #5a3d12, #946a1d); border-color: {TRIGO}; }}
.pcard .pos  {{ font-size: 14px; font-weight: 600; opacity: .85; }}
.pcard .nome {{ font-size: 24px; font-weight: 800; margin: 4px 0 2px 0; }}
.pcard.p1 .nome {{ font-size: 30px; }}
.pcard .pct  {{ font-size: 38px; font-weight: 900; line-height: 1.1; }}
.pcard.p1 .pct {{ font-size: 48px; }}
.pcard .bar  {{ height: 7px; border-radius: 4px; background: rgba(255,255,255,.2); margin-top: 10px; overflow: hidden; }}
.pcard .bar > div {{ height: 100%; background: rgba(255,255,255,.9); border-radius: 4px; }}
.pcard .badge {{
    display: inline-block; margin-top: 10px; padding: 3px 11px; font-size: 13px; font-weight: 600;
    background: rgba(255,255,255,.2); border-radius: 6px;
}}
@media (max-width: 900px) {{ .podio {{ grid-template-columns: 1fr; }} }}
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────
# Dados auxiliares
# ─────────────────────────────────────────────────────────────
TRADUCAO_CULTURAS = {
    "rice": "Arroz", "maize": "Milho", "chickpea": "Grão-de-bico",
    "kidneybeans": "Feijão-vermelho", "pigeonpeas": "Feijão-guandu",
    "mothbeans": "Feijão-moth", "mungbean": "Feijão-mungo",
    "blackgram": "Feijão-da-índia", "lentil": "Lentilha",
    "pomegranate": "Romã", "banana": "Banana", "mango": "Manga",
    "grapes": "Uva", "watermelon": "Melancia", "muskmelon": "Melão",
    "apple": "Maçã", "orange": "Laranja", "papaya": "Mamão",
    "coconut": "Coco", "cotton": "Algodão", "jute": "Juta", "coffee": "Café",
    "sorghum": "Sorgo (Jowar)", "sugarcane": "Cana-de-açúcar", "wheat": "Trigo",
    "groundnut": "Amendoim", "soybean": "Soja", "ginger": "Gengibre", "turmeric": "Cúrcuma",
}

# chave: (rótulo, mínimo, máximo, passo, formato, padrão, unidade curta)
PARAMS = {
    "N":    ("Nitrogênio (N) — mg/kg", 0, 140, 1, "%d", 50, "mg/kg"),
    "P":    ("Fósforo (P) — mg/kg", 5, 145, 1, "%d", 40, "mg/kg"),
    "K":    ("Potássio (K) — mg/kg", 5, 205, 1, "%d", 40, "mg/kg"),
    "temp": ("Temperatura média (°C)", 8.0, 44.0, 0.5, "%.1f", 25.0, "°C"),
    "hum":  ("Umidade relativa (%)", 14.0, 100.0, 0.5, "%.1f", 65.0, "%"),
    "ph":   ("pH do solo", 3.5, 9.9, 0.1, "%.1f", 6.5, "pH"),
    "rain": ("Precipitação (mm)", 20.0, 300.0, 5.0, "%.1f", 120.0, "mm"),
}
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CHAVES = list(PARAMS.keys())

CENARIOS = {
    "Personalizado (ajuste manual)": None,
    "Referência: Milho": {"N": 80, "P": 48, "K": 20, "temp": 22.5, "hum": 65.0, "ph": 6.2, "rain": 85.0},
    "Referência: Leguminosas": {"N": 20, "P": 60, "K": 20, "temp": 24.0, "hum": 58.0, "ph": 5.7, "rain": 105.0},
    "Referência: Arroz (solo úmido)": {"N": 90, "P": 42, "K": 43, "temp": 20.8, "hum": 82.0, "ph": 6.5, "rain": 202.9},
    "Referência: Maçã (clima frio)": {"N": 20, "P": 134, "K": 199, "temp": 22.3, "hum": 92.3, "ph": 5.9, "rain": 110.0},
}


# ─────────────────────────────────────────────────────────────
# Modelos e dataset (opcional) do Kaggle
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def carregar_modelos():
    scaler = joblib.load("models/scaler.joblib")
    modelo = joblib.load("models/modelo_random_forest.pkl")
    return scaler, modelo


@st.cache_data
def carregar_perfis_ideais():
    """Média de cada variável por cultura (Crop Recommendation, Kaggle).
    Opcional: se o CSV não existir, o app funciona sem a comparação."""
    for caminho in ("data/dados_combinados.csv", "data/Crop_recommendation.csv", "data/crop_recommendation.csv", "Crop_recommendation.csv"):
        if os.path.exists(caminho):
            df = pd.read_csv(caminho)
            return df.groupby("label")[FEATURES].mean(), df[FEATURES].min(), df[FEATURES].max()
    return None, None, None


try:
    scaler, modelo = carregar_modelos()
except Exception as e:
    st.error(f"Não foi possível carregar os modelos da pasta 'models/': {e}")
    st.stop()

perfis, f_min, f_max = carregar_perfis_ideais()

# ─────────────────────────────────────────────────────────────
# Estado e sincronização slider ⇄ campo numérico (tempo real)
# ─────────────────────────────────────────────────────────────
for k, (_, mn, mx, stp, fmt, padrao, _u) in PARAMS.items():
    st.session_state.setdefault(f"sl_{k}", padrao)
    st.session_state.setdefault(f"num_{k}", padrao)


def _do_slider(k):
    st.session_state[f"num_{k}"] = st.session_state[f"sl_{k}"]


def _do_numero(k):
    st.session_state[f"sl_{k}"] = st.session_state[f"num_{k}"]


def _aplicar_cenario():
    dados = CENARIOS[st.session_state["cenario"]]
    if dados:
        for k, v in dados.items():
            tipo = type(PARAMS[k][5])
            st.session_state[f"sl_{k}"] = tipo(v)
            st.session_state[f"num_{k}"] = tipo(v)
        st.toast(f"Cenário carregado: {st.session_state['cenario']}", icon="📂")


def campo(k):
    rotulo, mn, mx, stp, fmt, _p, _u = PARAMS[k]
    c1, c2 = st.columns([3, 1.1])
    c1.slider(rotulo, mn, mx, step=stp, key=f"sl_{k}", on_change=_do_slider, args=(k,))
    c2.number_input(
        rotulo, mn, mx, step=stp, format=fmt, key=f"num_{k}",
        on_change=_do_numero, args=(k,), label_visibility="collapsed",
    )
    return st.session_state[f"sl_{k}"]


# ─────────────────────────────────────────────────────────────
# Cabeçalho
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero">
  <h1>🌱 Sistema de Apoio à Decisão Agrícola</h1>
  <p>Recomendação inteligente de culturas com Random Forest, treinado com a base Crop Recommendation (Kaggle).</p>
  <div class="tags"><span>Random Forest</span><span>22 culturas</span><span>Resultado em tempo real</span></div>
</div>
""",
    unsafe_allow_html=True,
)

col_form, col_res = st.columns([1.05, 1.35], gap="large")

# ─────────────────────────────────────────────────────────────
# COLUNA ESQUERDA — parâmetros
# ─────────────────────────────────────────────────────────────
with col_form:
    with st.container(border=True):
        st.markdown('<p class="sec-title">🎛️ Parâmetros da área</p>'
                    '<p class="sec-sub">Mova os sliders: o ranking atualiza na hora.</p>',
                    unsafe_allow_html=True)
        st.selectbox("📂 Carregar cenário de referência", list(CENARIOS.keys()),
                     key="cenario", on_change=_aplicar_cenario)

    with st.container(border=True):
        st.markdown('<p class="sec-title">🧪 Macronutrientes do solo</p>', unsafe_allow_html=True)
        N = campo("N")
        P = campo("P")
        K = campo("K")

    with st.container(border=True):
        st.markdown('<p class="sec-title">🌦️ Clima e condições do solo</p>', unsafe_allow_html=True)
        temperature = campo("temp")
        humidity = campo("hum")
        ph = campo("ph")
        rainfall = campo("rain")

    if st.button("↺ Restaurar valores padrão", use_container_width=True):
        for k, v in PARAMS.items():
            st.session_state[f"sl_{k}"] = v[5]
            st.session_state[f"num_{k}"] = v[5]
        st.rerun()

# ─────────────────────────────────────────────────────────────
# Inferência
# ─────────────────────────────────────────────────────────────
entrada = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=FEATURES)
probs = modelo.predict_proba(scaler.transform(entrada))[0]

df = pd.DataFrame({"Cultura_Ingles": modelo.classes_, "Probabilidade": probs * 100})
df["Cultura"] = df["Cultura_Ingles"].apply(lambda x: TRADUCAO_CULTURAS.get(str(x).lower(), str(x).title()))
df = df.sort_values("Probabilidade", ascending=False).reset_index(drop=True)

top3 = df.head(3)
top5 = df.head(5)
lider = df.iloc[0]
margem = lider["Probabilidade"] - df.iloc[1]["Probabilidade"]

# ─────────────────────────────────────────────────────────────
# COLUNA DIREITA — resultados
# ─────────────────────────────────────────────────────────────
with col_res:
    st.markdown('<p class="sec-title">🏆 Top 3 culturas recomendadas</p>'
                '<p class="sec-sub">Ordenadas pela probabilidade prevista pelo modelo.</p>',
                unsafe_allow_html=True)

    rotulos = ["1º lugar", "2º lugar", "3º lugar"]
    selos = ["Recomendação principal", "Alternativa forte", "Alternativa"]
    html = '<div class="podio">'
    for i, r in top3.iterrows():
        html += (
            f'<div class="pcard p{i + 1}">'
            f'<div class="pos">{rotulos[i]}</div>'
            f'<div class="nome">{r["Cultura"]}</div>'
            f'<div class="pct">{r["Probabilidade"]:.1f}%</div>'
            f'<div class="bar"><div style="width:{min(r["Probabilidade"], 100):.1f}%"></div></div>'
            f'<span class="badge">{selos[i]}</span></div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    # Feedback da busca
    if lider["Probabilidade"] >= 60:
        st.success(f"**Confiança alta:** {lider['Cultura']} se destaca com {margem:.1f} pontos de vantagem sobre a 2ª opção.")
    elif lider["Probabilidade"] >= 35:
        st.info(f"**Confiança moderada:** {lider['Cultura']} lidera, mas {df.iloc[1]['Cultura']} é uma alternativa próxima ({margem:.1f} pontos).")
    else:
        st.warning("**Confiança baixa:** as condições se encaixam em várias culturas. Revise os parâmetros ou compare as 3 primeiras.")

    if ph < 5.5:
        st.warning("⚠️ Solo ácido (pH < 5,5): considere calagem antes do plantio.")
    elif ph > 7.5:
        st.warning("⚠️ Solo alcalino (pH > 7,5): pode limitar a absorção de nutrientes.")

    aba_rank, aba_comp, aba_conf = st.tabs(["📊 Ranking", "🔬 Solo vs. ideal", "🎯 Confiança"])

    # Gráfico 1 — ranking Top 5
    with aba_rank:
        fig = px.bar(
            top5.iloc[::-1], x="Probabilidade", y="Cultura", orientation="h",
            text="Probabilidade", color="Probabilidade",
            color_continuous_scale=["#244a33", VERDE],
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False,
                          marker_line_width=0)
        fig.update_layout(
            xaxis_title="Probabilidade de adequação (%)", yaxis_title=None,
            coloraxis_showscale=False, height=330,
            margin=dict(l=10, r=40, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e6efe9", size=14),
            xaxis=dict(range=[0, max(top5["Probabilidade"].max() * 1.2, 10)], gridcolor=BORDA),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Gráfico 2 — radar: seu solo x perfil médio da cultura líder
    with aba_comp:
        nomes = ["N", "P", "K", "Temp.", "Umidade", "pH", "Chuva"]
        atuais = [N, P, K, temperature, humidity, ph, rainfall]
        fig_r = go.Figure()

        if perfis is not None and lider["Cultura_Ingles"] in perfis.index:
            def norm(vals):
                return [(v - lo) / (hi - lo) * 100 if hi > lo else 0
                        for v, lo, hi in zip(vals, f_min.values, f_max.values)]

            ideal = perfis.loc[lider["Cultura_Ingles"]].values
            fig_r.add_trace(go.Scatterpolar(
                r=norm(ideal) + [norm(ideal)[0]], theta=nomes + [nomes[0]],
                name=f"Perfil médio: {lider['Cultura']}", fill="toself",
                line=dict(color=TRIGO, width=2, dash="dot"), fillcolor="rgba(229,192,123,.12)"))
            r_user = norm(atuais)
            legenda = "Percentual da faixa do dataset (0–100)"
        else:
            r_user = [(v - PARAMS[k][1]) / (PARAMS[k][2] - PARAMS[k][1]) * 100 for v, k in zip(atuais, CHAVES)]
            legenda = "Percentual da faixa do controle (0–100)"
            st.caption("Coloque o CSV do Kaggle em `data/Crop_recommendation.csv` para comparar com o perfil ideal.")

        fig_r.add_trace(go.Scatterpolar(
            r=r_user + [r_user[0]], theta=nomes + [nomes[0]], name="Sua área", fill="toself",
            line=dict(color=VERDE, width=3), fillcolor="rgba(123,216,143,.28)"))
        fig_r.update_layout(
            polar=dict(bgcolor="rgba(0,0,0,0)",
                       radialaxis=dict(range=[0, 100], gridcolor=BORDA, tickfont=dict(size=11)),
                       angularaxis=dict(gridcolor=BORDA)),
            height=380, margin=dict(l=40, r=40, t=20, b=40),
            paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e6efe9", size=13),
            legend=dict(orientation="h", y=-0.1),
        )
        st.plotly_chart(fig_r, use_container_width=True)
        st.caption(legenda)

    # Gráfico 3 — medidor de confiança
    with aba_conf:
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=lider["Probabilidade"],
            number={"suffix": "%", "font": {"size": 44}},
            delta={"reference": df.iloc[1]["Probabilidade"], "suffix": " pts vs. 2ª", "increasing": {"color": VERDE}},
            title={"text": f"Confiança em {lider['Cultura']}", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": VERDE},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 35], "color": "#2b2f2c"},
                    {"range": [35, 60], "color": "#2f3a30"},
                    {"range": [60, 100], "color": "#34513b"},
                ],
            },
        ))
        fig_g.update_layout(height=320, margin=dict(l=30, r=30, t=60, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e6efe9"))
        st.plotly_chart(fig_g, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# Tabela completa
# ─────────────────────────────────────────────────────────────
st.divider()
with st.expander("🔍 Tabela completa de probabilidades"):
    st.dataframe(
        df[["Cultura", "Probabilidade"]].rename(columns={"Probabilidade": "Probabilidade (%)"}),
        column_config={"Probabilidade (%)": st.column_config.ProgressColumn(
            "Probabilidade (%)", format="%.2f%%", min_value=0, max_value=100)},
        use_container_width=True, hide_index=False,
    )

# ─────────────────────────────────────────────────────────────
# Crie também o arquivo  .streamlit/config.toml  com este conteúdo
# (é o que realmente elimina o vermelho dos sliders):
#
# [theme]
# base = "dark"
# primaryColor = "#7bd88f"
# backgroundColor = "#0e1512"
# secondaryBackgroundColor = "#16211b"
# textColor = "#e6efe9"
# ─────────────────────────────────────────────────────────────
