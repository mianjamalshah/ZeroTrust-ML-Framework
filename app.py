import streamlit as st
from src.ml.telemetry_mapper import TelemetryFeatureMapper
from src.ml.unsw_telemetry_mapper import UNSWTelemetryMapper
from src.ml.train_multidataset import MultiDatasetRiskPredictor
from src.zt_engine.policy_engine import ZeroTrustPolicyEngine
from src.ui.simulator_tab import render_simulator_tab, render_sandbox_tab
from src.ui.benchmarks_tab import render_benchmarks_tab
from src.ui.notes_tab import render_notes_tab

st.set_page_config(page_title="Zero Trust ML SOC Dashboard", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_engine(dataset_name: str, algorithm_name: str):
    mapper = UNSWTelemetryMapper() if dataset_name == "UNSW-NB15" else TelemetryFeatureMapper()
    predictor = MultiDatasetRiskPredictor(dataset_name=dataset_name, algorithm_name=algorithm_name)
    return mapper, predictor, ZeroTrustPolicyEngine()

with st.sidebar:
    st.title("🛡️ Zero Trust SOC")
    st.markdown("**MSc Computing Dissertation Prototype**")
    st.divider()
    selected_dataset = st.selectbox("Active Training Dataset", ["NSL-KDD", "UNSW-NB15"])
    selected_algo = st.selectbox("Active AI Algorithm", ["XGBoost", "LightGBM", "Random Forest", "Neural Network (MLP)"])
    mapper, predictor, zt_engine = load_engine(selected_dataset, selected_algo)
    st.success(f"● {selected_algo} ({selected_dataset}) Active")
    st.divider()
    st.markdown("**Risk Decision Bands**")
    st.markdown("🟢 **0 – 34:** `ALLOW`\n\n🟡 **35 – 69:** `STEP-UP MFA`\n\n🔴 **70 – 100:** `DENY & ISOLATE`")

st.title("Intelligent Cloud-Based Zero Trust IDS & Risk-Based Access Control")
st.caption(f"Active Engine: **{selected_algo}** trained on **{selected_dataset}** + 5-Pillar Policy Decision Point")

tab_sim, tab_sandbox, tab_bench, tab_notes = st.tabs([
    "🚨 Live Attack Simulator",
    "🎛️ 5-Pillar Policy Sandbox",
    "📊 Multi-Dataset Benchmarks",
    "📘 Notes & How Everything Works",
])

with tab_sim:
    render_simulator_tab(mapper, predictor, zt_engine)
with tab_sandbox:
    render_sandbox_tab(zt_engine)
with tab_bench:
    render_benchmarks_tab()
with tab_notes:
    render_notes_tab()