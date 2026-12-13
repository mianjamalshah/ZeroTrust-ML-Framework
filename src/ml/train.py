import json
import os
import time
from typing import Dict, Any, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from .preprocess import FEATURE_COLUMNS, enforce_schema, prepare_datasets
from .telemetry_mapper import TelemetryFeatureMapper

def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

def save_evaluation_plots(results: Dict[str, Dict[str, Any]], feature_names: List[str], importances: np.ndarray, results_dir: str = "results") -> None:
    os.makedirs(results_dir, exist_ok=True)
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (model_name, res) in zip(axes, results.items()):
        cm_dict = res["binary_metrics"]["confusion_matrix"]
        cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{model_name}\nF1={res['binary_metrics']['f1_score']} | FPR={res['binary_metrics']['false_positive_rate']}")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Good (0)", "Pred: Bad (1)"])
        ax.set_yticklabels(["Actual: Good (0)", "Actual: Bad (1)"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black", fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "phase1_confusion_matrices.png"), dpi=150)
    plt.close(fig)

    top_idx = np.argsort(importances)[-15:]
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.barh([feature_names[i] for i in top_idx], importances[top_idx], color="#003566")
    ax2.set_title("Top 15 Behavioural Telemetry Features (Good vs. Bad Activity)")
    ax2.set_xlabel("Relative Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "phase1_feature_importances.png"), dpi=150)
    plt.close(fig2)

def train_and_evaluate(use_nsl_kdd: bool = True, model_output_path: str = "models/behavioural_model.joblib", results_dir: str = "results") -> Dict[str, Any]:
    print("=== Phase 1: Preparing Datasets & Running Quality Audit ===")
    data = prepare_datasets(use_nsl_kdd=use_nsl_kdd)
    print(f"Dataset Used: {data['dataset_name']}")
    print("KDD99 Audit Report:", json.dumps(data["kdd99_audit"], indent=2))

    X_train, X_test = data["X_train"], data["X_test"]
    y_train_bin, y_test_bin = data["y_train_bin"], data["y_test_bin"]

    label_encoder = LabelEncoder()
    y_train_multi = label_encoder.fit_transform(data["y_train_multi"])
    y_test_multi = label_encoder.transform(data["y_test_multi"])

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=18, class_weight="balanced", n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=180, max_depth=6, learning_rate=0.1, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", n_jobs=-1, random_state=42),
    }

    summary_results: Dict[str, Dict[str, Any]] = {}
    best_model_name, best_f1, best_bin_model = "", -1.0, None

    for name, clf in models.items():
        print(f"\n--- Training {name} (Binary: Good vs. Bad) ---")
        t0 = time.perf_counter()
        clf.fit(X_train, y_train_bin)
        train_time_sec = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        infer_ms_per_req = round(((time.perf_counter() - t1) / len(X_test)) * 1000, 4)

        metrics = compute_binary_metrics(y_test_bin, y_pred, y_prob)
        summary_results[name] = {
            "train_time_sec": train_time_sec,
            "avg_inference_latency_ms": infer_ms_per_req,
            "binary_metrics": metrics,
        }
        print(json.dumps(summary_results[name], indent=2))

        if metrics["f1_score"] > best_f1:
            best_f1, best_model_name, best_bin_model = metrics["f1_score"], name, clf

    print("\n--- Training XGBoost Multi-Class Threat Classifier (5 Categories) ---")
    multi_clf = XGBClassifier(n_estimators=180, max_depth=6, learning_rate=0.1, eval_metric="mlogloss", n_jobs=-1, random_state=42)
    multi_clf.fit(X_train, y_train_multi)
    multi_preds = multi_clf.predict(X_test)
    multi_acc = round(float(accuracy_score(y_test_multi, multi_preds)), 4)
    multi_f1 = round(float(f1_score(y_test_multi, multi_preds, average="weighted")), 4)

    train_medians = data["train_df"][FEATURE_COLUMNS].median(numeric_only=True).to_dict()
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    joblib.dump({
        "best_model_name": best_model_name,
        "binary_model": best_bin_model,
        "multiclass_model": multi_clf,
        "label_encoder": label_encoder,
        "feature_names_out": data["feature_names_out"],
        "train_medians": train_medians,
        "dataset_name": data["dataset_name"],
    }, model_output_path)

    save_evaluation_plots(summary_results, data["feature_names_out"], best_bin_model.feature_importances_, results_dir=results_dir)

    report = {
        "dataset_used": data["dataset_name"],
        "kdd99_quality_audit": data["kdd99_audit"],
        "selected_best_binary_model": best_model_name,
        "models": summary_results,
        "multiclass_threat_classifier": {
            "classes": list(label_encoder.classes_),
            "accuracy": multi_acc,
            "weighted_f1": multi_f1,
        },
    }
    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(results_dir, "phase1_ml_evaluation.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[SUCCESS] Best model ({best_model_name}) saved to {model_output_path}")
    print(f"[SUCCESS] Evaluation report saved to {report_path}")
    return report

class BehaviouralRiskPredictor:
    def __init__(self, preprocessor_path: str = "models/preprocessor.joblib", model_path: str = "models/behavioural_model.joblib"):
        prep_bundle = joblib.load(preprocessor_path)
        model_bundle = joblib.load(model_path)
        self.preprocessor = prep_bundle["preprocessor"]
        self.binary_model = model_bundle["binary_model"]
        self.multiclass_model = model_bundle["multiclass_model"]
        self.label_encoder = model_bundle["label_encoder"]
        self.train_medians = model_bundle["train_medians"]
        self.model_name = model_bundle["best_model_name"]

    def _explain_row(self, row: pd.Series, bad_prob: float, threat_cat: str) -> str:
        drivers = []
        if row.get("num_failed_logins", 0) > 0:
            drivers.append(f"failed logins={int(row['num_failed_logins'])}")
        if row.get("root_shell", 0) > 0 or row.get("su_attempted", 0) > 0:
            drivers.append("privilege escalation flag detected")
        if row.get("serror_rate", 0) >= 0.5:
            drivers.append(f"high SYN error rate ({row['serror_rate']:.2f})")
        if row.get("count", 0) > max(15, self.train_medians.get("count", 5) * 3):
            drivers.append(f"connection burst (count={int(row['count'])})")
        if row.get("dst_host_diff_srv_rate", 0) >= 0.5:
            drivers.append(f"multi-service host scan ({row['dst_host_diff_srv_rate']:.2f})")
        if str(row.get("flag", "SF")) in {"S0", "REJ", "RSTOS0"}:
            drivers.append(f"abnormal TCP flag ({row['flag']})")

        if bad_prob < 0.35:
            return f"Good activity (anomaly probability {bad_prob:.2f}): traffic and session telemetry align with baseline enterprise behaviour."
        driver_text = ", ".join(drivers[:3]) if drivers else "anomalous packet/session feature distribution"
        return f"Bad activity suspected [{threat_cat}] (anomaly probability {bad_prob:.2f}): triggered by {driver_text}."

    def predict_features(self, features_df: pd.DataFrame) -> List[Dict[str, Any]]:
        clean_df = enforce_schema(features_df[FEATURE_COLUMNS])
        X_proc = self.preprocessor.transform(clean_df)
        bad_probs = self.binary_model.predict_proba(X_proc)[:, 1]
        multi_idx = self.multiclass_model.predict(X_proc)
        threat_cats = self.label_encoder.inverse_transform(multi_idx)

        outputs: List[Dict[str, Any]] = []
        for idx, (_, row) in enumerate(clean_df.iterrows()):
            prob = float(bad_probs[idx])
            cat = str(threat_cats[idx]) if prob >= 0.5 else "Normal"
            status = "Bad" if prob >= 0.5 else "Good"
            outputs.append({
                "activity_status": status,
                "threat_category": cat,
                "anomaly_probability": round(prob, 4),
                "behavioural_risk_score": round(prob * 100.0, 2),
                "model_used": self.model_name,
                "explanation": self._explain_row(row, prob, cat),
            })
        return outputs

if __name__ == "__main__":
    train_and_evaluate(use_nsl_kdd=True)
    print("\n=== Verifying Log-to-Feature Mapper on Simulated Cloud Lab Logs ===")
    mapper = TelemetryFeatureMapper()
    flows, auths = mapper.generate_sample_lab_logs()
    extracted_features = mapper.transform_logs(flows, auths)
    predictor = BehaviouralRiskPredictor()
    predictions = predictor.predict_features(extracted_features)
    for sample_idx in [0, 39, 40]:
        hint = flows.loc[sample_idx, "scenario_hint"]
        pred = predictions[sample_idx]
        print(f"\nScenario: {hint}")
        print(f"  -> Classification: {pred['activity_status']} ({pred['threat_category']})")
        print(f"  -> Risk Score:     {pred['behavioural_risk_score']}/100")
        print(f"  -> Explanation:    {pred['explanation']}")