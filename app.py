from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
MODEL_DIR = OUTPUTS / "models"
DL_DIR = OUTPUTS / "deep_learning"
REPORT_DIR = OUTPUTS / "evaluation"
DATA_PATH = ROOT / "data" / "GamingStudy_data.csv"
THRESHOLD = 0.5

NUMERIC_COLS = ["Hours", "streams", "Age", "SWL_T", "SPIN_T", "Narcissism", "SPIN_SWL_Ratio"]
CATEGORICAL_COLS = ["Platform", "Gender", "Work", "Degree", "Game_Clean", "Playstyle_Clean", "whyplay_Clean"]
MODEL_NAMES = ["Logistic Regression", "Random Forest", "Tabular ResNet"]


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.BatchNorm1d(width)
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.layers(x))


class TabularResNet(nn.Module):
    """ResNet for tabular data: dense residual MLP, not an image model."""
    def __init__(self, input_dim: int, width: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(input_dim, width), nn.BatchNorm1d(width), nn.ReLU())
        self.blocks = nn.Sequential(ResidualBlock(width, dropout), ResidualBlock(width, dropout))
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x))).squeeze(1)


@st.cache_resource
def load_artifacts():
    logistic = joblib.load(MODEL_DIR / "logistic_regression.joblib")
    forest = joblib.load(MODEL_DIR / "random_forest.joblib")
    checkpoint = torch.load(DL_DIR / "tabular_resnet_best.pt", map_location="cpu", weights_only=True)
    dl_preprocessor = joblib.load(DL_DIR / "tabular_resnet_preprocessor.joblib")
    resnet = TabularResNet(checkpoint["input_dim"], checkpoint["width"], checkpoint["dropout"])
    resnet.load_state_dict(checkpoint["model_state_dict"])
    resnet.eval()
    return {
        "preprocessor": logistic.named_steps["preprocessor"],
        "logreg": logistic,
        "rf": forest,
        "resnet": resnet,
        "dl_preprocessor": dl_preprocessor,
    }


@st.cache_data
def load_validation_examples():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, encoding="latin1")
    df = df[(df["accept"] == "Accept") & df["Hours"].notna() & (df["Hours"] <= 84)].copy()
    y = (df["GAD_T"] >= 10).astype(int)
    leakage = ["GAD1", "GAD2", "GAD3", "GAD4", "GAD5", "GAD6", "GAD7", "GAD_T", "GADE"]
    uninformative = ["S. No.", "Timestamp", "accept", "highestleague", "League", "Birthplace", "Residence", "Reference", "Residence_ISO3", "Birthplace_ISO3"]
    X = df.drop(columns=leakage + uninformative).copy()
    X["Game_Clean"] = X["Game"].where(X["Game"].isin(["League of Legends", "Counter Strike", "Starcraft 2", "World of Warcraft", "Other"]), "Other")
    X["Playstyle_Clean"] = X["Playstyle"].where(X["Playstyle"].isin([
        "Multiplayer - online - with real life friends", "Multiplayer - online - with strangers",
        "Multiplayer - online - with online acquaintances or teammates", "Singleplayer"]), "Other")
    X["whyplay_Clean"] = X["whyplay"].where(X["whyplay"].isin(["having fun", "improving", "winning", "relaxing"]), "Other")
    X["SPIN_SWL_Ratio"] = X["SPIN_T"] / (X["SWL_T"] + 1.0)
    X = X.drop(columns=["Game", "Playstyle", "whyplay"])
    X_train_val, _, y_train_val, _ = train_test_split(X, y, test_size=.20, stratify=y, random_state=42)
    _, X_val, _, _ = train_test_split(X_train_val, y_train_val, test_size=.25, stratify=y_train_val, random_state=42)
    # Only validation features are returned; target and respondent identifiers remain hidden.
    return X_val.sample(n=min(20, len(X_val)), random_state=6).reset_index(drop=True)


def category_options(preprocessor, column: str) -> list[str]:
    encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    index = CATEGORICAL_COLS.index(column)
    return [str(value) for value in encoder.categories_[index] if pd.notna(value)] or ["Other"]


def normalize_input(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    blocked = ["GAD1", "GAD2", "GAD3", "GAD4", "GAD5", "GAD6", "GAD7", "GAD_T", "GADE"]
    if any(column in frame.columns for column in blocked):
        raise ValueError("Kolom target atau item GAD tidak boleh menjadi input.")
    if "Game_Clean" not in frame.columns and "Game" in frame.columns:
        frame["Game_Clean"] = frame["Game"].where(frame["Game"].isin(["League of Legends", "Counter Strike", "Starcraft 2", "World of Warcraft", "Other"]), "Other")
    if "Playstyle_Clean" not in frame.columns and "Playstyle" in frame.columns:
        frame["Playstyle_Clean"] = frame["Playstyle"].where(frame["Playstyle"].isin([
            "Multiplayer - online - with real life friends", "Multiplayer - online - with strangers",
            "Multiplayer - online - with online acquaintances or teammates", "Singleplayer"]), "Other")
    if "whyplay_Clean" not in frame.columns and "whyplay" in frame.columns:
        frame["whyplay_Clean"] = frame["whyplay"].where(frame["whyplay"].isin(["having fun", "improving", "winning", "relaxing"]), "Other")
    if "SPIN_SWL_Ratio" not in frame.columns and {"SPIN_T", "SWL_T"}.issubset(frame.columns):
        frame["SPIN_SWL_Ratio"] = frame["SPIN_T"] / (frame["SWL_T"] + 1.0)
    required = ["Hours", "streams", "Age", "SWL_T", "SPIN_T", "Narcissism"] + CATEGORICAL_COLS
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("Kolom input belum lengkap: " + ", ".join(missing))
    for column in NUMERIC_COLS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[NUMERIC_COLS + CATEGORICAL_COLS]


def predict_all(artifacts: dict, df_input: pd.DataFrame) -> dict[str, float]:
    X = normalize_input(df_input)
    probabilities = {
        "Logistic Regression": float(artifacts["logreg"].predict_proba(X)[0, 1]),
        "Random Forest": float(artifacts["rf"].predict_proba(X)[0, 1]),
    }
    X_dl = artifacts["dl_preprocessor"].transform(X).astype(np.float32)
    with torch.no_grad():
        probabilities["Tabular ResNet"] = float(torch.sigmoid(artifacts["resnet"](torch.from_numpy(X_dl))).item())
    probabilities["Ensemble (rata-rata)"] = float(np.mean(list(probabilities.values())))
    return probabilities


def risk_label(probability: float) -> str:
    return "Sedang-Berat" if probability >= THRESHOLD else "Rendah-Ringan"


def render_prediction(probabilities: dict[str, float]):
    ensemble = probabilities["Ensemble (rata-rata)"]
    st.markdown("### Hasil prediksi")
    result_col, probability_col = st.columns([1, 2])
    with result_col:
        predicted_category = risk_label(ensemble)
        st.metric("Kategori prediksi", predicted_category)
        st.caption(f"Batas kategori: {THRESHOLD:.0%}")
    with probability_col:
        st.progress(min(max(ensemble, 0.0), 1.0), text=f"Skor untuk label Sedang-Berat: {ensemble:.1%}")
        st.caption(f"{ensemble:.1%} {'di atas' if ensemble >= THRESHOLD else 'di bawah'} batas {THRESHOLD:.0%}, jadi kategorinya {predicted_category}.")

    st.markdown("**Hasil per model**")
    model_rows = []
    for name in MODEL_NAMES:
        score = probabilities[name]
        model_rows.append({"Model":name, "Skor Sedang-Berat":f"{score:.1%}", "Kategori":risk_label(score)})
    model_rows.append({"Model":"Ensemble (rata-rata)", "Skor Sedang-Berat":f"{ensemble:.1%}", "Kategori":risk_label(ensemble)})
    st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True)
    chart = pd.Series({name:probabilities[name] for name in MODEL_NAMES + ["Ensemble (rata-rata)"]}, name="Skor Sedang-Berat")
    st.bar_chart(chart, horizontal=True, x_label="Skor model")


st.set_page_config(page_title="Deteksi Dini Risiko Kecemasan Sedang-Berat pada Gamer Online", layout="wide")
st.title("Deteksi Dini Risiko Kecemasan Sedang-Berat pada Gamer Online")

required_files = [
    MODEL_DIR / "logistic_regression.joblib", MODEL_DIR / "random_forest.joblib",
    DL_DIR / "tabular_resnet_best.pt", DL_DIR / "tabular_resnet_preprocessor.joblib",
    DL_DIR / "best_experiment_history.csv", REPORT_DIR / "test_metrics.csv",
    REPORT_DIR / "confusion_matrices.json", REPORT_DIR / "random_forest_feature_importance.csv",
    REPORT_DIR / "test_predictions.csv",
]
missing = [path.relative_to(ROOT).as_posix() for path in required_files if not path.exists()]
if missing:
    st.error("Artefak belum lengkap. Jalankan notebook 06 terlebih dahulu: " + ", ".join(missing))
    st.stop()
try:
    artifacts = load_artifacts()
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()

metrics = pd.read_csv(REPORT_DIR / "test_metrics.csv")
confusion = json.loads((REPORT_DIR / "confusion_matrices.json").read_text(encoding="utf-8"))
feature_importance = pd.read_csv(REPORT_DIR / "random_forest_feature_importance.csv")
test_predictions = pd.read_csv(REPORT_DIR / "test_predictions.csv")
dl_history = pd.read_csv(DL_DIR / "best_experiment_history.csv")

with st.sidebar:
    st.header("Data Pemain")
    input_source = st.selectbox("Sumber input", ["Baris validation nyata", "Isi manual", "Unggah CSV"])
    previous_source = st.session_state.get("prediction_source")
    if previous_source != input_source:
        st.session_state.pop("player_input", None)
        st.session_state.pop("last_probabilities", None)
        st.session_state["prediction_source"] = input_source
    df_input = None
    uploaded_file = None
    submitted = False

    if input_source == "Isi manual":
        preprocessor = artifacts["preprocessor"]
        with st.form("player_form"):
            st.subheader("Pola bermain")
            age = st.slider("Usia", 18, 63, 22)
            gender = st.selectbox("Gender", category_options(preprocessor, "Gender"))
            hours = st.slider("Jam bermain per minggu", 0.0, 84.0, 15.0, .5)
            streams = st.slider("Aktivitas menonton / streaming game", 0.0, 168.0, 8.0, 1.0)
            platform = st.selectbox("Platform", category_options(preprocessor, "Platform"))
            game = st.selectbox("Jenis game", category_options(preprocessor, "Game_Clean"))
            playstyle = st.selectbox("Gaya bermain", category_options(preprocessor, "Playstyle_Clean"))
            whyplay = st.selectbox("Alasan bermain", category_options(preprocessor, "whyplay_Clean"))
            work = st.selectbox("Pekerjaan", category_options(preprocessor, "Work"))
            degree = st.selectbox("Pendidikan", category_options(preprocessor, "Degree"))
            st.subheader("Skor survei")
            swl = st.slider("SWL_T - kepuasan hidup", 5, 35, 20)
            spin = st.slider("SPIN_T - skor SPIN", 0.0, 68.0, 20.0, 1.0)
            narcissism = st.slider("Narcissism", 1.0, 5.0, 2.0, .1)
            submitted = st.form_submit_button("Prediksi risiko", type="primary")
        if submitted:
            df_input = pd.DataFrame([{
                "Hours":hours, "streams":streams, "Age":age, "SWL_T":swl, "SPIN_T":spin,
                "Narcissism":narcissism, "SPIN_SWL_Ratio":spin/(swl+1.0),
                "Platform":platform, "Gender":gender, "Work":work, "Degree":degree,
                "Game_Clean":game, "Playstyle_Clean":playstyle, "whyplay_Clean":whyplay,
            }])
            st.session_state["player_input"] = df_input
            st.session_state["last_probabilities"] = predict_all(artifacts, df_input)

    elif input_source == "Baris validation nyata":
        try:
            examples = load_validation_examples()
            example_index = st.selectbox("Pilih baris", list(range(1, len(examples)+1)), format_func=lambda n:f"Baris {n:02d}")
            validation_key = f"validation-{example_index}"
            if st.session_state.get("prediction_input_key") != validation_key:
                st.session_state.pop("last_probabilities", None)
                st.session_state["prediction_input_key"] = validation_key
            df_input = examples.iloc[[example_index-1]]
            with st.expander("Lihat fitur terpilih"):
                st.dataframe(pd.DataFrame({"Fitur":df_input.columns,"Nilai":df_input.iloc[0].astype(str).values}), width="stretch", hide_index=True)
            submitted = st.button("Prediksi risiko", type="primary")
            if submitted:
                st.session_state["player_input"] = df_input
                st.session_state["last_probabilities"] = predict_all(artifacts, df_input)
        except Exception as exc:
            st.error(f"Contoh validation tidak dapat dimuat: {exc}")

    else:
        st.caption("Unggah fitur baru tanpa kolom GAD atau target.")
        uploaded_file = st.file_uploader("File CSV", type=["csv"])


t1, t2, t3, t4 = st.tabs(["Prediksi", "Penjelasan", "Evaluasi Model", "Tentang"])

with t1:
    if input_source == "Unggah CSV":
        if uploaded_file is not None:
            try:
                batch = pd.read_csv(uploaded_file)
                batch_X = normalize_input(batch)
                batch_probs = {
                    "Logistic Regression":artifacts["logreg"].predict_proba(batch_X)[:,1],
                    "Random Forest":artifacts["rf"].predict_proba(batch_X)[:,1],
                }
                batch_dl = artifacts["dl_preprocessor"].transform(batch_X).astype(np.float32)
                with torch.no_grad():
                    batch_probs["Tabular ResNet"] = torch.sigmoid(artifacts["resnet"](torch.from_numpy(batch_dl))).numpy()
                result = batch.copy()
                for model_name, scores in batch_probs.items():
                    slug = model_name.lower().replace(" ", "_")
                    result[f"{slug}_score"] = scores
                    result[f"{slug}_category"] = [risk_label(float(score)) for score in scores]
                average = np.mean(np.column_stack(list(batch_probs.values())), axis=1)
                result["ensemble_average_score"] = average
                result["ensemble_category"] = [risk_label(float(score)) for score in average]
                st.dataframe(result.head(25), width="stretch", hide_index=True)
                st.download_button("Unduh hasil prediksi", result.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="hasil_prediksi.csv", mime="text/csv")
            except Exception as exc:
                st.error(f"CSV belum sesuai fitur model: {exc}")
        else:
            st.info("Unggah CSV fitur untuk menampilkan prediksi ketiga model.")
    else:
        row = st.session_state.get("player_input")
        if row is None:
            st.info("Isi data pada sidebar, lalu klik Prediksi risiko.")
        elif "last_probabilities" in st.session_state:
            render_prediction(st.session_state["last_probabilities"])
        else:
            st.info("Isi data di sidebar, lalu klik Prediksi risiko.")

with t2:
    st.subheader("Faktor yang paling berpengaruh")
    st.caption("Ringkasan global model; bukan penjelasan sebab-akibat untuk individu.")
    feature_names = artifacts["preprocessor"].get_feature_names_out()
    coef = pd.Series(artifacts["logreg"].named_steps["model"].coef_[0], index=feature_names)
    coef.index = coef.index.str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    rf_importance = pd.Series(artifacts["rf"].named_steps["model"].feature_importances_, index=feature_names)
    rf_importance.index = rf_importance.index.str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    left, right = st.columns(2)
    with left:
        st.markdown("**Logistic Regression**")
        st.caption("Koefisien positif mendorong skor model ke label 1; negatif ke label 0.")
        st.bar_chart(coef.reindex(coef.abs().sort_values(ascending=False).head(12).index).sort_values(), horizontal=True)
    with right:
        st.markdown("**Random Forest**")
        st.caption("Feature importance global pada model.")
        st.bar_chart(rf_importance.sort_values().tail(12), horizontal=True)

with t3:
    st.subheader("Evaluasi pada test set")
    st.caption("Ketiga model memakai split dan threshold yang sama. Test set digunakan untuk evaluasi akhir.")
    display_names = {"Accuracy":"Accuracy", "Precision positive":"Precision", "Recall positive":"Recall",
                     "F1 positive":"F1", "Macro-F1":"Macro-F1", "ROC-AUC":"ROC-AUC", "PR-AUC":"PR-AUC",
                     "Generalization gap (train-test Macro-F1)":"Generalization gap",
                     "Training time (s)":"Training time (s)", "Inference time (s)":"Inference time (s)",
                     "Inference time (ms/sample)":"Inference time (ms/sample)"}
    st.dataframe(metrics.rename(columns=display_names).round(4), width="stretch", hide_index=True)
    st.subheader("Confusion matrix")
    matrix_cols = st.columns(3)
    for col, name in zip(matrix_cols, MODEL_NAMES):
        col.markdown(f"**{name}**")
        col.dataframe(pd.DataFrame(confusion[name], index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]), width="stretch")
    st.subheader("Kurva ROC")
    y_true = test_predictions["y_true"].astype(int).to_numpy()
    fpr_grid = np.linspace(0, 1, 101)
    roc_data = {"FPR":fpr_grid, "Random baseline":fpr_grid}
    for name, slug in [("Logistic Regression","logistic_regression"), ("Random Forest","random_forest"), ("Tabular ResNet","tabular_resnet")]:
        fpr, tpr, _ = roc_curve(y_true, test_predictions[f"{slug}_probability"].to_numpy())
        roc_data[name] = np.interp(fpr_grid, fpr, tpr)
    st.line_chart(pd.DataFrame(roc_data).set_index("FPR"), x_label="False positive rate", y_label="True positive rate")
    st.subheader("Training dan validation loss - ResNet")
    st.line_chart(dl_history.set_index("epoch")[["train_loss", "validation_loss"]], x_label="Epoch", y_label="BCE loss")

with t4:
    st.subheader("Tentang proyek")
    st.markdown("**Judul:** Deteksi Dini Risiko Kecemasan Sedang-Berat pada Gamer Online Berdasarkan Pola Bermain dan Faktor Psikologis.")
    st.markdown("**Model:** Logistic Regression, Random Forest, dan Tabular ResNet (residual MLP untuk data tabular).")
    st.markdown("**Target:** GAD_T >= 10. Item GAD dan GAD_T tidak digunakan sebagai fitur input untuk mencegah kebocoran label.")
    st.markdown("**SDG 3.4:** proyek pembelajaran yang mengangkat topik kesehatan mental dan kesejahteraan.")
    st.caption("Aplikasi untuk pembelajaran model. Keluaran mengikuti label dataset dan bukan diagnosis; data latih mencakup responden usia 18-63 tahun. Input tidak disimpan.")
