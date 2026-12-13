import json
import os
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

from src.ml.preprocess import FEATURE_COLUMNS, enforce_schema, map_labels
from src.ml.unsw_preprocess import UNSW_FEATURE_COLUMNS, load_unsw_datasets

def _build_classifiers():
    lgbm_bin = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.1, random_state=42, n_jobs=-1, verbose=-1) if HAS_LGBM else HistGradientBoostingClassifier(random_state=42)
    lgbm_mul = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.1, random_state=42, n_jobs=-1, verbose=-1) if HAS_LGBM else HistGradientBoostingClassifier(random_state=42)
    return {
        "Random Forest": (
            RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
            RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="logloss"),
            XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="mlogloss"),
        ),
        "LightGBM": (lgbm_bin, lgbm_mul),
        "Neural Network (MLP)": (
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=25, early_stopping=True, random_state=42),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=25, early_stopping=True, random_state=42),
        ),
    }

def _evaluate_dataset(dataset_name: str, X_train, y_bin_tr, y_cat_tr, X_test, y_bin_te, y_cat_te, preprocessor, feat_cols):
    le = LabelEncoder()
    y_mul_tr = le.fit_transform(y_cat_tr)
    known_mask = pd.Series(y_cat_te).isin(le.classes_).values

    models_bundle = {"preprocessor": preprocessor, "label_encoder": le, "feature_columns": feat_cols, "algorithms": {}}
    metrics_out = {}

    for algo_name, (bin_clf, mul_clf) in _build_classifiers().items():
        t0 = time.perf_counter()
        bin_clf.fit(X_train, y_bin_tr)
        mul_clf.fit(X_train, y_mul_tr)
        train_sec = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        probs = bin_clf.predict_proba(X_test)[:, 1]
        inf_ms = round(((time.perf_counter() - t1) * 1000.0) / max(1, len(X_test)), 5)

        preds = (probs >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_bin_te, preds).ravel()
        mul_preds = le.inverse_transform(mul_clf.predict(X_test[known_mask]))
        mul_acc = round(float(accuracy_score(np.array(y_cat_te)[known_mask], mul_preds)), 4)

        models_bundle["algorithms"][algo_name] = {"binary": bin_clf, "multiclass": mul_clf}
        metrics_out[algo_name] = {
            "accuracy": round(float(accuracy_score(y_bin_te, preds)), 4),
            "precision": round(float(precision_score(y_bin_te, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_bin_te, preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_bin_te, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_bin_te, probs)), 4),
            "false_positive_rate": round(float(fp / max(1, fp + tn)), 4),
            "multiclass_accuracy": mul_acc,
            "train_time_sec": train_sec,
            "avg_inference_latency_ms": inf_ms,
        }
        print(f"[{dataset_name}] {algo_name:20s} | Acc: {metrics_out[algo_name]['accuracy']*100:.2f}% | F1: {metrics_out[algo_name]['f1_score']:.4f} | AUC: {metrics_out[algo_name]['roc_auc']:.4f}")

    return models_bundle, metrics_out

def run_phase2_training():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    cols = FEATURE_COLUMNS + ["label", "difficulty_level"]
    nsl_tr = map_labels(enforce_schema(pd.read_csv("datasets/nsl-kdd/KDDTrain+.txt", names=cols)))
    nsl_te = map_labels(enforce_schema(pd.read_csv("datasets/nsl-kdd/KDDTest+.txt", names=cols)))

    nsl_prep = None
    if os.path.exists("models/preprocessor.joblib"):
        try:
            loaded = joblib.load("models/preprocessor.joblib")
            nsl_prep = loaded["preprocessor"] if isinstance(loaded, dict) and "preprocessor" in loaded else (loaded if hasattr(loaded, "transform") else None)
        except Exception:
            nsl_prep = None

    if nsl_prep is None:
        cat_cols = ["protocol_type", "service", "flag"]
        num_cols = [c for c in FEATURE_COLUMNS if c not in cat_cols]
        nsl_prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ])
        X_nsl_tr = nsl_prep.fit_transform(nsl_tr[FEATURE_COLUMNS])
    else:
        X_nsl_tr = nsl_prep.transform(nsl_tr[FEATURE_COLUMNS])

    X_nsl_te = nsl_prep.transform(nsl_te[FEATURE_COLUMNS])
    y_nsl_bin_tr = (nsl_tr["attack_category"] != "Normal").astype(int).values
    y_nsl_bin_te = (nsl_te["attack_category"] != "Normal").astype(int).values

    nsl_bundle, nsl_metrics = _evaluate_dataset(
        "NSL-KDD", X_nsl_tr, y_nsl_bin_tr, nsl_tr["attack_category"].values,
        X_nsl_te, y_nsl_bin_te, nsl_te["attack_category"].values, nsl_prep, FEATURE_COLUMNS
    )
    joblib.dump(nsl_bundle, "models/nsl_kdd_models.joblib")

    X_unsw_tr, unsw_tr, X_unsw_te, unsw_te, unsw_prep, unsw_source = load_unsw_datasets()
    unsw_bundle, unsw_metrics = _evaluate_dataset(
        "UNSW-NB15", X_unsw_tr, unsw_tr["binary_label"].values, unsw_tr["attack_category"].values,
        X_unsw_te, unsw_te["binary_label"].values, unsw_te["attack_category"].values, unsw_prep, UNSW_FEATURE_COLUMNS
    )
    joblib.dump(unsw_bundle, "models/unsw_nb15_models.joblib")

    summary = {"unsw_source": unsw_source, "datasets": {"NSL-KDD": nsl_metrics, "UNSW-NB15": unsw_metrics}}
    with open("results/phase2_multidataset_evaluation.json", "w") as f:
        json.dump(summary, f, indent=2)

    algos = list(nsl_metrics.keys())
    x = np.arange(len(algos))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(x - width/2, [nsl_metrics[a]["f1_score"] for a in algos], width, label="NSL-KDD", color="#2b5c8f")
    axes[0].bar(x + width/2, [unsw_metrics[a]["f1_score"] for a in algos], width, label="UNSW-NB15", color="#1b9e77")
    axes[0].set_title("F1-Score Across Datasets & Algorithms")
    axes[0].set_xticks(x); axes[0].set_xticklabels(algos, rotation=15); axes[0].set_ylim(0, 1.05); axes[0].legend()

    axes[1].bar(x - width/2, [nsl_metrics[a]["roc_auc"] for a in algos], width, label="NSL-KDD", color="#2b5c8f")
    axes[1].bar(x + width/2, [unsw_metrics[a]["roc_auc"] for a in algos], width, label="UNSW-NB15", color="#1b9e77")
    axes[1].set_title("ROC-AUC Across Datasets & Algorithms")
    axes[1].set_xticks(x); axes[1].set_xticklabels(algos, rotation=15); axes[1].set_ylim(0, 1.05); axes[1].legend()
    plt.tight_layout()
    plt.savefig("results/phase2_multidataset_comparison.png", dpi=150)
    plt.close()

    lgbm_unsw = unsw_bundle["algorithms"]["LightGBM"]["binary"]
    cm = confusion_matrix(unsw_te["binary_label"].values, lgbm_unsw.predict(X_unsw_te))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Attack"])
    disp.plot(cmap="Blues")
    plt.title("UNSW-NB15 Confusion Matrix (LightGBM)")
    plt.tight_layout()
    plt.savefig("results/phase2_unsw_confusion_matrix.png", dpi=150)
    plt.close()
    print("Phase 2 multi-dataset training complete!")

class MultiDatasetRiskPredictor:
    def __init__(self, dataset_name: str = "NSL-KDD", algorithm_name: str = "XGBoost"):
        path = "models/unsw_nb15_models.joblib" if dataset_name == "UNSW-NB15" else "models/nsl_kdd_models.joblib"
        if not os.path.exists(path):
            run_phase2_training()
        self.dataset_name = dataset_name
        self.algorithm_name = algorithm_name
        try:
            self.bundle = joblib.load(path)
        except Exception:
            run_phase2_training()
            self.bundle = joblib.load(path)
        self.preprocessor = self.bundle["preprocessor"]
        self.le = self.bundle["label_encoder"]
        self.feat_cols = self.bundle["feature_columns"]
        algo_pair = self.bundle["algorithms"][algorithm_name]
        self.bin_clf = algo_pair["binary"]
        self.mul_clf = algo_pair["multiclass"]

    def predict_features(self, features_df: pd.DataFrame):
        X = self.preprocessor.transform(features_df[self.feat_cols])
        probs = self.bin_clf.predict_proba(X)[:, 1]
        cats = self.le.inverse_transform(self.mul_clf.predict(X))
        results = []
        for idx, (prob, cat) in enumerate(zip(probs, cats)):
            risk = round(float(prob) * 100.0, 2)
            is_bad = risk >= 50.0
            row = features_df.iloc[idx]
            if self.dataset_name == "UNSW-NB15":
                driver = f"proto={row.get('proto')}, service={row.get('service')}, state={row.get('state')}, rate={row.get('rate'):.0f}/s, sttl={int(row.get('sttl', 0))}"
            else:
                driver = f"service={row.get('service')}, flag={row.get('flag')}, count={int(row.get('count', 0))}, failed_logins={int(row.get('num_failed_logins', 0))}, root_shell={int(row.get('root_shell', 0))}"
            results.append({
                "behavioural_risk_score": risk,
                "activity_status": "Bad" if is_bad else "Good",
                "threat_category": str(cat) if is_bad else "Normal",
                "explanation": f"[{self.dataset_name} | {self.algorithm_name}] Risk {risk}/100 ({driver}).",
            })
        return results

if __name__ == "__main__":
    run_phase2_training()
