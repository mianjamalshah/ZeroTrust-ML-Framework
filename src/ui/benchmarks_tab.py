import json
import os
import pandas as pd
import streamlit as st

def render_benchmarks_tab():
    st.subheader("📊 Multi-Dataset & Multi-Algorithm Benchmark Evaluation")
    if os.path.exists("results/phase2_multidataset_evaluation.json"):
        with open("results/phase2_multidataset_evaluation.json", "r") as f:
            p2 = json.load(f)
        st.caption(f"**UNSW-NB15 Source:** {p2.get('unsw_source', 'UNSW-NB15')}")

        rows = []
        for ds_name, algos in p2["datasets"].items():
            for algo_name, m in algos.items():
                rows.append({
                    "Dataset": ds_name,
                    "Algorithm": algo_name,
                    "Accuracy": f"{m['accuracy']*100:.2f}%",
                    "Precision": f"{m['precision']*100:.2f}%",
                    "Recall": f"{m['recall']*100:.2f}%",
                    "F1-Score": m["f1_score"],
                    "ROC-AUC": m["roc_auc"],
                    "FPR": f"{m['false_positive_rate']*100:.2f}%",
                    "Multi-Class Acc": f"{m['multiclass_accuracy']*100:.2f}%",
                    "Train (s)": m["train_time_sec"],
                    "Latency (ms/flow)": m["avg_inference_latency_ms"],
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        c1, c2 = st.columns(2)
        if os.path.exists("results/phase2_multidataset_comparison.png"):
            c1.image("results/phase2_multidataset_comparison.png", caption="Cross-Dataset F1 & ROC-AUC Comparison (4 Algorithms)")
        if os.path.exists("results/phase2_unsw_confusion_matrix.png"):
            c2.image("results/phase2_unsw_confusion_matrix.png", caption="UNSW-NB15 Confusion Matrix (LightGBM)")
    else:
        st.warning("Run `python -m src.ml.train_multidataset` first to generate multi-dataset benchmarks.")