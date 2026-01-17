import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
import datetime

# Page configuration
st.set_page_config(page_title="Analyse de Séries Temporelles", layout="wide")

st.title("📊 Application d'Analyse et Prédiction de Séries Temporelles")
st.markdown("""
Cette application permet de charger une série temporelle, d'analyser sa stationnarité,
de la décomposer et d'effectuer des prédictions à l'aide des modèles ARIMA/SARIMA.
""")

# --- 1. CHARGEMENT DU FICHIER ---
st.sidebar.header("1. Chargement des données")
uploaded_file = st.sidebar.file_uploader("Choisissez un fichier CSV ou Excel", type=["csv", "xlsx"])

def load_data(file):
    try:
        if isinstance(file, str):
            if file.endswith('.csv'):
                df = pd.read_csv(file)
            else:
                df = pd.read_excel(file)
        else:
            if file.name.endswith('.csv'):
                df = pd.read_csv(file)
            else:
                df = pd.read_excel(file)
        return df
    except Exception as e:
        if 'st' in globals() and hasattr(st, 'error'):
            st.error(f"Erreur lors du chargement : {e}")
        else:
            print(f"Erreur lors du chargement : {e}")
        return None

def preprocess_data(df, date_col, target_col, freq="Automatique"):
    df = df[[date_col, target_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(by=date_col)
    df.set_index(date_col, inplace=True)

    if freq == "Automatique":
        inferred_freq = pd.infer_freq(df.index)
        if inferred_freq:
            df = df.asfreq(inferred_freq)
    else:
        df = df.asfreq(freq.split(' ')[0])

    df[target_col] = df[target_col].interpolate(method='linear')
    return df

if uploaded_file is not None:
    df_raw = load_data(uploaded_file)

    if df_raw is not None:
        st.write("### Aperçu des données")
        st.dataframe(df_raw.head())

        # Sélection des colonnes
        cols = df_raw.columns.tolist()
        date_col = st.sidebar.selectbox("Sélectionnez la colonne des dates", cols)
        target_col = st.sidebar.selectbox("Sélectionnez la colonne de la série (valeurs)", cols)

        try:
            freq_option = st.sidebar.selectbox("Fréquence des données", ["Automatique", "D (Journalier)", "W (Hebdomadaire)", "M (Mensuel)", "Q (Trimestriel)", "Y (Annuel)"])

            df = preprocess_data(df_raw, date_col, target_col, freq_option)

            # --- 2. VISUALISATION ---
            st.divider()
            st.write("## 📈 Analyse de la série")

            col1, col2 = st.columns([2, 1])

            with col1:
                st.write("### Série Originale")
                fig_orig = go.Figure()
                fig_orig.add_trace(go.Scatter(x=df.index, y=df[target_col], mode='lines', name='Observé'))
                fig_orig.update_layout(xaxis_title="Date", yaxis_title=target_col)
                st.plotly_chart(fig_orig, use_container_width=True)

            with col2:
                st.write("### Test de Stationnarité (ADF)")
                result = adfuller(df[target_col].dropna())
                p_value = result[1]
                st.metric("P-Value", f"{p_value:.4f}")
                if p_value < 0.05:
                    st.success("La série est probablement stationnaire (p < 0.05).")
                else:
                    st.error("La série n'est probablement pas stationnaire (p >= 0.05). Une différenciation peut être nécessaire.")

                with st.expander("Détails du test ADF"):
                    st.write(f"Statistique ADF : {result[0]}")
                    st.write(f"Valeurs critiques : {result[4]}")

            # Décomposition STL
            st.write("### Décomposition STL (Tendance, Saisonnalité, Résidus)")
            period_stl = st.number_input("Période de saisonnalité pour STL (ex: 12 pour mensuel)", min_value=2, value=12)
            if len(df) >= 2 * period_stl:
                stl = STL(df[target_col], period=period_stl)
                res = stl.fit()

                fig_stl, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
                axes[0].plot(df[target_col])
                axes[0].set_title('Original')
                axes[1].plot(res.trend)
                axes[1].set_title('Tendance')
                axes[2].plot(res.seasonal)
                axes[2].set_title('Saisonnalité')
                axes[3].plot(res.resid)
                axes[3].set_title('Résidus')
                plt.tight_layout()
                st.pyplot(fig_stl)
            else:
                st.warning("Pas assez de données pour la décomposition STL avec cette période.")

            # --- 3 & 4. MODÉLISATION ---
            st.divider()
            st.write("## 🤖 Modélisation")

            model_type = st.radio("Choisissez le modèle", ["ARIMA", "SARIMA"])

            st.write("#### Paramètres du modèle")
            c1, c2, c3 = st.columns(3)
            p = c1.number_input("p (AR)", min_value=0, value=1)
            d = c2.number_input("d (Diff)", min_value=0, value=1)
            q = c3.number_input("q (MA)", min_value=0, value=1)

            if model_type == "SARIMA":
                c4, c5, c6, c7 = st.columns(4)
                P = c4.number_input("P (Saisonnier AR)", min_value=0, value=1)
                D = c5.number_input("D (Saisonnier Diff)", min_value=0, value=1)
                Q = c6.number_input("Q (Saisonnier MA)", min_value=0, value=1)
                s = c7.number_input("s (Période saisonnière)", min_value=2, value=12)
                order = (p, d, q)
                seasonal_order = (P, D, Q, s)
            else:
                order = (p, d, q)
                seasonal_order = (0, 0, 0, 0)

            horizon = st.slider("Horizon de prédiction (pas de temps)", min_value=1, max_value=100, value=12)

            if st.button("Entraîner et Prédire"):
                with st.spinner("Entraînement du modèle en cours..."):
                    try:
                        if model_type == "ARIMA":
                            model = SARIMAX(df[target_col], order=order)
                        else:
                            model = SARIMAX(df[target_col], order=order, seasonal_order=seasonal_order)

                        results = model.fit(disp=False)

                        # Prédiction
                        forecast = results.get_forecast(steps=horizon)
                        forecast_df = forecast.summary_frame()

                        # --- 5 & 6. RÉSULTATS ---
                        st.write("### Résultats de la prédiction")

                        fig_pred = go.Figure()

                        # Série observée
                        fig_pred.add_trace(go.Scatter(x=df.index, y=df[target_col], name='Observé'))

                        # Prédiction
                        fig_pred.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['mean'], name='Prédiction', line=dict(color='red')))

                        # Intervalle de confiance
                        fig_pred.add_trace(go.Scatter(
                            x=forecast_df.index.tolist() + forecast_df.index.tolist()[::-1],
                            y=forecast_df['mean_ci_upper'].tolist() + forecast_df['mean_ci_lower'].tolist()[::-1],
                            fill='toself',
                            fillcolor='rgba(255,0,0,0.2)',
                            line=dict(color='rgba(255,255,255,0)'),
                            hoverinfo="skip",
                            showlegend=False,
                            name='Intervalle de confiance'
                        ))

                        fig_pred.update_layout(title=f"Prédiction {model_type}", xaxis_title="Date", yaxis_title=target_col)
                        st.plotly_chart(fig_pred, use_container_width=True)

                        # Zoom sur la période récente
                        st.write("### Comparaison Zoomée (Période récente + Prédiction)")
                        last_n = st.slider("Nombre de points passés à afficher", 10, len(df), min(50, len(df)))

                        fig_zoom = go.Figure()
                        recent_df = df.tail(last_n)
                        fig_zoom.add_trace(go.Scatter(x=recent_df.index, y=recent_df[target_col], name='Observé (Récent)'))
                        fig_zoom.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['mean'], name='Prédiction', line=dict(color='red')))
                        fig_zoom.update_layout(title="Zoom sur la période récente et prédiction")
                        st.plotly_chart(fig_zoom, use_container_width=True)

                    except Exception as e:
                        st.error(f"Erreur lors de la modélisation : {e}")

        except Exception as e:
            st.error(f"Erreur de traitement des données : {e}")
            st.info("Assurez-vous que la colonne des dates est bien au format date.")

else:
    st.info("Veuillez charger un fichier CSV ou Excel dans la barre latérale pour commencer.")

    # Illustration avec des données simulées si aucun fichier n'est chargé
    if st.checkbox("Afficher un exemple avec des données simulées"):
        date_rng = pd.date_range(start='2020-01-01', periods=100, freq='M')
        data = np.sin(np.linspace(0, 20, 100)) + np.linspace(0, 5, 100) + np.random.normal(0, 0.5, 100)
        example_df = pd.DataFrame({'Date': date_rng, 'Ventes': data})
        st.write("Exemple de format attendu :")
        st.dataframe(example_df.head())

        fig_ex = go.Figure()
        fig_ex.add_trace(go.Scatter(x=example_df['Date'], y=example_df['Ventes'], mode='lines'))
        fig_ex.update_layout(title="Exemple de série temporelle", xaxis_title="Date", yaxis_title="Valeur")
        st.plotly_chart(fig_ex, use_container_width=True)
