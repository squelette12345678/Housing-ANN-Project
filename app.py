import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="Housing ANN | Prédiction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_DIR / "ann_model.keras")
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    label_encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
    with open(MODEL_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, preprocessor, label_encoder, metadata

def get_category_options(preprocessor, categorical_features):
    """Récupère les modalités apprises par le OneHotEncoder du notebook."""
    options = {}
    try:
        encoder = preprocessor.named_transformers_["cat"]
        for feature, categories in zip(categorical_features, encoder.categories_):
            options[feature] = [str(value) for value in categories]
    except (KeyError, AttributeError, TypeError):
        pass
    return options

def main():
    st.title("🏠 Housing ANN")
    st.subheader("Plateforme intelligente de prédiction du statut d'ameublement")
    st.write(
        "Renseignez les caractéristiques du logement. Le modèle ANN entraîné "
        "dans le notebook analysera les données et estimera son statut d'ameublement."
    )

    required_files = [
        MODEL_DIR / "ann_model.keras",
        MODEL_DIR / "preprocessor.joblib",
        MODEL_DIR / "label_encoder.joblib",
        MODEL_DIR / "model_metadata.json",
    ]
    missing = [p.name for p in required_files if not p.exists()]
    if missing:
        st.error(
            "Les fichiers du modèle sont manquants dans le dossier `models/` : "
            + ", ".join(missing)
        )
        st.info(
            "Exécutez toutes les cellules du notebook jusqu'à la section "
            "« Sauvegarde du modèle », puis placez les quatre fichiers générés "
            "dans le dossier `models/` de cette application."
        )
        st.stop()

    try:
        model, preprocessor, label_encoder, metadata = load_artifacts()
    except Exception as exc:
        st.error("Impossible de charger les artefacts du modèle.")
        st.exception(exc)
        st.stop()

    numeric_features = metadata.get("numeric_features", [])
    categorical_features = metadata.get("categorical_features", [])
    input_features = metadata.get("input_features", numeric_features + categorical_features)
    category_options = get_category_options(preprocessor, categorical_features)

    with st.sidebar:
        st.header("À propos du modèle")
        st.write("**Modèle :** Réseau de neurones artificiels (ANN)")
        st.write(f"**Architecture retenue :** {metadata.get('best_architecture', 'Non renseignée')}")
        if metadata.get("test_accuracy") is not None:
            st.metric("Accuracy sur le test", f"{metadata['test_accuracy']:.1%}")
        if metadata.get("test_f1_macro") is not None:
            st.metric("F1-score macro sur le test", f"{metadata['test_f1_macro']:.3f}")
        st.caption(
            "Les performances affichées proviennent de l'évaluation réalisée "
            "dans le notebook. Elles ne garantissent pas les résultats sur tous les logements."
        )

    st.markdown("---")
    st.header("Caractéristiques du logement")
    st.caption("Les champs sont générés à partir des variables enregistrées dans le notebook.")

    with st.form("housing_prediction_form"):
        values = {}
        left, right = st.columns(2)
        for index, feature in enumerate(input_features):
            column = left if index % 2 == 0 else right
            with column:
                if feature in numeric_features:
                    values[feature] = st.number_input(
                        feature.replace("_", " ").capitalize(),
                        value=0.0,
                        step=1.0,
                        format="%.2f",
                        help=f"Valeur numérique pour {feature}.",
                    )
                elif feature in categorical_features:
                    options = category_options.get(feature, [])
                    if options:
                        values[feature] = st.selectbox(
                            feature.replace("_", " ").capitalize(),
                            options=options,
                        )
                    else:
                        values[feature] = st.text_input(
                            feature.replace("_", " ").capitalize()
                        )
                else:
                    values[feature] = st.text_input(
                        feature.replace("_", " ").capitalize()
                    )

        submitted = st.form_submit_button(
            "🔍 Lancer la prédiction",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            input_df = pd.DataFrame(
                [[values.get(feature) for feature in input_features]],
                columns=input_features,
            )
            transformed = preprocessor.transform(input_df).astype("float32")
            probabilities = model.predict(transformed, verbose=0)[0]
            predicted_index = int(np.argmax(probabilities))
            predicted_class = label_encoder.inverse_transform([predicted_index])[0]

            st.markdown("---")
            st.header("Résultat de la prédiction")
            st.success(f"Statut d'ameublement prédit : **{predicted_class}**")

            probability_df = pd.DataFrame({
                "Statut": label_encoder.classes_,
                "Probabilité": probabilities,
            }).sort_values("Probabilité", ascending=False)

            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric("Classe prédite", str(predicted_class))
                st.metric("Probabilité associée", f"{probabilities[predicted_index]:.1%}")
            with col2:
                st.subheader("Probabilités par classe")
                chart_df = probability_df.set_index("Statut")
                st.bar_chart(chart_df)
                st.dataframe(
                    probability_df.assign(
                        **{"Probabilité (%)": (probability_df["Probabilité"] * 100).round(2)}
                    )[["Statut", "Probabilité (%)"]],
                    hide_index=True,
                    use_container_width=True,
                )
            st.caption(
                "Cette sortie est une prédiction statistique du modèle ANN, "
                "et non une expertise immobilière."
            )
        except Exception as exc:
            st.error("La prédiction n'a pas pu être effectuée. Vérifiez les valeurs saisies.")
            st.exception(exc)

    with st.expander("Méthodologie du projet"):
        st.markdown(
            """
            1. Prétraitement des variables numériques et catégorielles.
            2. Encodage de la variable cible `furnishingstatus`.
            3. Comparaison de trois architectures ANN : small, medium et large.
            4. Sélection de l'architecture selon la perte de validation.
            5. Prédiction et affichage des probabilités des classes.
            """
        )

    st.markdown("---")
    st.caption("Projet académique — Housing ANN | Application développée avec Streamlit")

if __name__ == "__main__":
    main()
