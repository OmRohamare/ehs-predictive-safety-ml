"""
ML & NLP Training Pipeline for EHS Risk & Safety Analytics
Trains and evaluates:
  1. Incident Severity Risk Classifier (RandomForestClassifier)
  2. CAPA Closure Delay Predictor (GradientBoostingClassifier)
  3. NLP Hazard Classifier (TF-IDF + LogisticRegression)
  4. Smart CAPA Recommender (TF-IDF + Cosine NearestNeighbors)
"""

from __future__ import annotations

import json
import datetime as dt
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_generator import INCIDENTS_CSV, SEVERITY_LEVELS, generate_initial_datasets
from external_datasets import load_plant1_observations, load_stefanini_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEVERITY_MODEL_PATH = MODELS_DIR / "severity_model.joblib"
DELAY_MODEL_PATH = MODELS_DIR / "closure_delay_model.joblib"
NLP_MODEL_PATH = MODELS_DIR / "nlp_hazard_classifier.joblib"
CAPA_RECOMMENDER_PATH = MODELS_DIR / "capa_recommender.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

SEVERITY_CAT_COLS = ["Dept", "Hazard_Type", "Shift", "Worker_Type"]
SEVERITY_NUM_COLS = ["Experience_Months", "Overtime_Hrs", "PPE_Compliance", "Recent_Dept_Training_Hrs"]

DELAY_CAT_COLS = ["Dept", "Hazard_Type", "Category", "Report_Status", "Shift"]
DELAY_NUM_COLS = ["Target_Days", "Recent_Dept_Training_Hrs", "Overtime_Hrs"]


def _extract_top_importances(pipeline: Pipeline, top_k: int = 10) -> list[dict]:
    pre = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    feature_names = pre.get_feature_names_out()
    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1][:top_k]
    return [
        {"feature": str(feature_names[i]).replace("cat__", "").replace("num__", ""), "importance": round(float(importances[i]), 4)}
        for i in order
    ]


def train_all_models() -> dict:
    if not INCIDENTS_CSV.exists():
        generate_initial_datasets()

    df = pd.read_csv(INCIDENTS_CSV).dropna(subset=["Date", "Category", "Hazard_Type", "Dept", "Description"])

    # -------------------------------------------------------------------------
    # 1. Incident Severity Risk Classifier (5-class + High/Med risk prob)
    # -------------------------------------------------------------------------
    X_sev = df[SEVERITY_CAT_COLS + SEVERITY_NUM_COLS].copy()
    y_sev = df["Category"].astype(str)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sev, y_sev, test_size=0.2, random_state=42, stratify=y_sev
    )

    sev_prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), SEVERITY_CAT_COLS),
            ("num", StandardScaler(), SEVERITY_NUM_COLS),
        ]
    )
    sev_pipe = Pipeline([
        ("prep", sev_prep),
        ("clf", RandomForestClassifier(
            n_estimators=220, max_depth=12, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )),
    ])
    sev_pipe.fit(X_tr, y_tr)
    y_pred_sev = sev_pipe.predict(X_te)

    # Also evaluate binary "Elevated Severity" (Low/Med/High vs Near Miss/No Severity)
    sev_acc = float(accuracy_score(y_te, y_pred_sev))
    sev_f1 = float(f1_score(y_te, y_pred_sev, average="weighted"))
    cm_labels = [c for c in SEVERITY_LEVELS if c in set(y_sev)]
    sev_cm = confusion_matrix(y_te, y_pred_sev, labels=cm_labels).tolist()

    joblib.dump(sev_pipe, SEVERITY_MODEL_PATH)

    # -------------------------------------------------------------------------
    # 2. CAPA Closure Delay Predictor (Binary Classification)
    # -------------------------------------------------------------------------
    X_del = df[DELAY_CAT_COLS + DELAY_NUM_COLS].copy()
    y_del = df["Closure_Delayed"].astype(int)

    X_dtr, X_dte, y_dtr, y_dte = train_test_split(
        X_del, y_del, test_size=0.2, random_state=42, stratify=y_del
    )
    del_prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), DELAY_CAT_COLS),
            ("num", StandardScaler(), DELAY_NUM_COLS),
        ]
    )
    del_pipe = Pipeline([
        ("prep", del_prep),
        ("clf", GradientBoostingClassifier(
            n_estimators=160, learning_rate=0.06, max_depth=4, random_state=42
        )),
    ])
    del_pipe.fit(X_dtr, y_dtr)
    y_pred_del = del_pipe.predict(X_dte)
    y_prob_del = del_pipe.predict_proba(X_dte)[:, 1]

    del_acc = float(accuracy_score(y_dte, y_pred_del))
    del_f1 = float(f1_score(y_dte, y_pred_del))
    del_auc = float(roc_auc_score(y_dte, y_prob_del))

    joblib.dump(del_pipe, DELAY_MODEL_PATH)

    # -------------------------------------------------------------------------
    # 3. NLP Hazard Classifier (Hybrid: Plant 1 Synthetic + Plant 1 Obs + Kaggle Stefanini)
    # -------------------------------------------------------------------------
    text_series = (df["Description"].fillna("") + " " + df["Cause"].fillna("")).astype(str)
    y_haz = df["Hazard_Type"].astype(str)

    text_parts = [text_series]
    label_parts = [y_haz]

    stef_df = load_stefanini_dataset()
    ext_rows = 0
    if not stef_df.empty:
        ext_rows = len(stef_df)
        text_parts.append(stef_df["Description"].fillna("").astype(str))
        label_parts.append(stef_df["Hazard_Type"].astype(str))

    p1_obs_df = load_plant1_observations()
    p1_obs_rows = 0
    if not p1_obs_df.empty:
        p1_valid = p1_obs_df[p1_obs_df["Observation"].str.strip() != ""]
        p1_obs_rows = len(p1_valid)
        text_parts.append(
            (p1_valid["Observation"].astype(str) + " " + p1_valid["Action_Recommendation"].astype(str))
        )
        label_parts.append(p1_valid["Hazard_Type"].astype(str))

    nlp_texts = pd.concat(text_parts, ignore_index=True)
    nlp_labels = pd.concat(label_parts, ignore_index=True)

    X_ntr, X_nte, y_ntr, y_nte = train_test_split(
        nlp_texts, nlp_labels, test_size=0.2, random_state=42, stratify=nlp_labels
    )
    nlp_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=6000, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, C=3.0)),
    ])
    nlp_pipe.fit(X_ntr, y_ntr)
    y_pred_nlp = nlp_pipe.predict(X_nte)
    nlp_acc = float(accuracy_score(y_nte, y_pred_nlp))
    nlp_f1 = float(f1_score(y_nte, y_pred_nlp, average="weighted"))

    joblib.dump(nlp_pipe, NLP_MODEL_PATH)

    # -------------------------------------------------------------------------
    # 4. Smart CAPA Recommender (Cosine Similarity over Historical Incidents)
    # -------------------------------------------------------------------------
    rec_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, stop_words="english")
    X_rec = rec_vec.fit_transform(text_series)
    nn = NearestNeighbors(n_neighbors=5, metric="cosine")
    nn.fit(X_rec)

    capa_kb = df[["Sr_No", "Date", "Dept", "Hazard_Type", "Category", "Description", "Cause", "Corrective_Action"]].reset_index(drop=True)
    joblib.dump({"vectorizer": rec_vec, "nn": nn, "kb": capa_kb}, CAPA_RECOMMENDER_PATH)

    metrics = {
        "trained_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "training_rows": int(len(df)),
        "external_benchmark_rows": int(ext_rows),
        "plant1_observation_rows": int(p1_obs_rows),
        "nlp_total_rows": int(len(nlp_texts)),
        "severity_model": {
            "accuracy": round(sev_acc, 4),
            "weighted_f1": round(sev_f1, 4),
            "labels": cm_labels,
            "confusion_matrix": sev_cm,
            "top_features": _extract_top_importances(sev_pipe, top_k=10),
        },
        "closure_delay_model": {
            "accuracy": round(del_acc, 4),
            "f1": round(del_f1, 4),
            "roc_auc": round(del_auc, 4),
            "top_features": _extract_top_importances(del_pipe, top_k=10),
        },
        "nlp_hazard_model": {
            "accuracy": round(nlp_acc, 4),
            "weighted_f1": round(nlp_f1, 4),
            "classes": sorted(y_haz.unique().tolist()),
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    m = train_all_models()
    print(json.dumps(m, indent=2))
