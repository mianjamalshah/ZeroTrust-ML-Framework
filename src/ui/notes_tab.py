import streamlit as st

def render_notes_tab():
    st.header("📘 System Guide: Architecture, Functionality & Build")
    st.markdown(
        "Welcome to the **Intelligent Cloud-Based Zero Trust IDS & Risk-Based Access Control** platform. "
        "This guide explains how the system detects intrusions in real time, how each interactive module works, "
        "the datasets and machine learning models powering the engine, and how the application is built and deployed."
    )

    with st.expander("1. How the System Works (5-Stage Real-Time Pipeline)", expanded=True):
        st.markdown("""
        Unlike traditional perimeter security that trusts users after a single login, this framework continuously evaluates every network flow and session across **five automated stages**:

        1. **Telemetry Ingestion (`flow_logs` + `auth_logs`):**
           Captures live network packet metadata (source/destination IPs, ports, protocol, byte volumes, duration, and TCP flags) alongside host authentication events (failed logins, session success, privilege escalations, and sensitive file access).
        2. **Sliding-Window Feature Engineering (`TelemetryFeatureMapper` & `UNSWTelemetryMapper`):**
           Translates raw logs into structured behavioral feature vectors in real time using two rolling memory windows:
           - **2-Second Burst Window:** Tracks rapid connection spikes (`count`, `serror_rate`, `rerror_rate`) to detect volumetric floods and fast scans.
           - **100-Connection Host Window:** Tracks repeated service and port patterns (`dst_host_count`, `dst_host_diff_srv_rate`) to detect slow reconnaissance.
        3. **Leakage-Free Data Preprocessing (`ColumnTransformer`):**
           Applies `OneHotEncoder` (with `handle_unknown="ignore"`) to categorical protocol/service/state fields and `StandardScaler` to continuous telemetry metrics before inference.
        4. **Dual Machine Learning Scoring (`MultiDatasetRiskPredictor`):**
           Every flow is scored by the active trained model to produce:
           - **Binary Risk Probability:** Scales attack likelihood $P(\\text{Attack}) \\in [0, 1]$ into a **0–100 Behavioural Risk Score** (`Good` vs. `Bad`).
           - **Multi-Class Threat Classification:** Identifies the specific attack family (e.g., `DoS`, `Probe`, `R2L`, `U2R`, `Exploits`, `Reconnaissance`, `Fuzzers`, `Generic`, or `Backdoor`).
           - **Explainable Telemetry Drivers:** Surfaces the exact protocol, burst count, or login anomaly driving the score.
        5. **5-Pillar Zero Trust Policy Decision Point (`ZeroTrustPolicyEngine`):**
           Fuses the ML Behavioural Risk Score with Identity, Device Posture, Network Context, and Resource Sensitivity to enforce proportional access control (**`ALLOW`**, **`STEP-UP MFA`**, or **`DENY & ISOLATE`**).
        """)

    with st.expander("2. Interactive Dashboard User Guide (Feature Walkthrough)", expanded=True):
        st.markdown("""
        Use the sidebar and navigation tabs to test different models, replay cyberattacks, and inspect policy decisions:

        * **Sidebar — Live Engine Controls:**
          Switch dynamically between **Datasets (`NSL-KDD` / `UNSW-NB15`)** and **AI Algorithms (`XGBoost`, `LightGBM`, `Random Forest`, `Neural Network (MLP)`)** at any time without restarting the server.
        * **🚨 Tab 1 — Live Attack Simulator:**
          - **Preset Attack Scenarios:** Replay realistic packet streams—including normal HTTPS traffic, Neptune TCP SYN floods, ICMP Smurf floods, Nmap multi-port sweeps, and compromised Admin SSH rootkits—and watch risk scores escalate packet by packet.
          - **Live Unseen `KDDTest+` Replay:** Streams held-out test records across multiple attack classes to test real-time generalization.
          - **Custom Intruder Attack Builder:** Craft custom network and login attacks by configuring protocol, service, TCP flag, single vs. multi-port targeting, byte payloads, burst packet counts, login anomalies, and Zero Trust context signals.
        * **🎛️ Tab 2 — 5-Pillar Policy Sandbox:**
          An interactive "what-if" policy simulator with sliders and toggles for all five Zero Trust pillars, a live risk gauge, a pillar contribution bar chart, and a **Step-Up Hardware MFA** verification toggle showing how challenged users remediate medium-risk sessions.
        * **📊 Tab 3 — Multi-Dataset Benchmarks:**
          Displays the full cross-dataset and cross-algorithm evaluation table (Accuracy, Precision, Recall, F1-Score, ROC-AUC, False Positive Rate, Multi-Class Accuracy, and per-flow inference latency) alongside confusion matrices and comparison charts.
        """)

    with st.expander("3. 5-Pillar Zero Trust Risk Engine & Enforcement Rules", expanded=False):
        st.markdown("""
        The Policy Decision Point (PDP) calculates a weighted **Composite Risk Score** $R \\in [0, 100]$ across five Zero Trust pillars:

        $$R = 0.40 \\cdot S_{\\text{ML}} + 0.20 \\cdot S_{\\text{Identity}} + 0.15 \\cdot S_{\\text{Device}} + 0.15 \\cdot S_{\\text{Network}} + 0.10 \\cdot S_{\\text{Resource}}$$

        * **Behavioural ML ($S_{\\text{ML}}$, 40%):** Live 0–100 anomaly score predicted by the selected ML classifier.
        * **Identity & MFA ($S_{\\text{Identity}}$, 20%):** `10` if MFA is verified (or Step-Up MFA is completed); `75` if unverified (`+15` risk adjustment for external contractors).
        * **Device Posture ($S_{\\text{Device}}$, 15%):** `10` for compliant, patched, EDR-monitored devices; `85` for unmanaged or non-compliant endpoints.
        * **Network Context ($S_{\\text{Network}}$, 15%):** `10` for trusted corporate networks; `85` for anomalous geolocation or untrusted IP reputation.
        * **Resource Sensitivity ($S_{\\text{Resource}}$, 10%):** `Low = 15`, `Medium = 35`, `High = 65`, `Critical = 90`.
        * **Hard Security Guardrail:** When the ML engine detects high-confidence privilege escalation (`U2R`) or volumetric denial-of-service (`DoS`) with $S_{\\text{ML}} \\ge 70$, composite risk is automatically floored at **88.0** to guarantee immediate isolation.

        **Access Enforcement Bands:**
        * **0.0 – 34.9 (`ALLOW`):** Low risk — access granted under continuous background telemetry monitoring.
        * **35.0 – 69.9 (`STEP-UP MFA`):** Elevated/ambiguous risk — request paused for hardware MFA re-verification.
        * **70.0 – 100.0 (`DENY & ISOLATE`):** High risk — session terminated immediately and source IP quarantined.
        """)

        st.table({
            "Capability": [
                "Access Evaluation Frequency",
                "Compromised Admin Account",
                "Context Awareness",
                "Response Granularity",
            ],
            "Traditional Static RBAC": [
                "Checked once at initial login based on role",
                "Grants ALLOW because static role matches",
                "Unaware of device health, location, or packet bursts",
                "Binary only (Allow or Deny)",
            ],
            "Zero Trust ML Framework": [
                "Re-evaluated continuously on every network flow",
                "Overrides role and enforces DENY & ISOLATE on anomaly",
                "Fuses live ML telemetry with Identity, Device, Geo & Resource",
                "Graduated: ALLOW -> STEP-UP MFA -> DENY & ISOLATE",
            ],
        })

    with st.expander("4. Datasets & Machine Learning Algorithms", expanded=False):
        st.markdown("""
        #### Dataset Architecture
        1. **KDD Cup 1999 (Data Hygiene Audit):** Audited 494,021 legacy records and identified a **70.53% duplication rate** (348,438 redundant rows), demonstrating why deduplicated benchmarks are essential to prevent inflated accuracy.
        2. **NSL-KDD (41 Features — Primary Network + Host Benchmark):** Deduplicated `KDDTrain+` and `KDDTest+` corpus combining packet headers, 2-second/100-connection sliding-window statistics, and host login indicators (`num_failed_logins`, `hot`, `root_shell`), including 17 unseen test-set attack variants across `Normal`, `DoS`, `Probe`, `R2L`, and `U2R`.
        3. **UNSW-NB15 (42 Features — Modern Cloud Flow Benchmark):** Evaluates modern network flow telemetry including packet throughput (`rate`, `sload`, `dload`), Time-to-Live hop counts (`sttl`, `dttl`), TCP handshake round-trip timing (`tcprtt`, `synack`, `ackdat`), and connection-state trackers across `Normal`, `DoS`, `Exploits`, `Reconnaissance`, `Fuzzers`, `Generic`, and `Backdoor`.

        #### Benchmarked Machine Learning Models
        * **XGBoost:** Depth-wise gradient boosted decision trees delivering strong precision and microsecond inference latency.
        * **LightGBM:** Leaf-wise histogram gradient boosting optimized for ultra-fast inline packet scoring.
        * **Random Forest:** Bagged ensemble of decorrelated decision trees serving as a robust tabular baseline.
        * **Neural Network (`MLPClassifier`):** Multi-layer perceptron (`128 -> 64` hidden layers with early stopping) serving as a deep learning baseline.
        """)

    with st.expander("5. System Build, Repository Layout & Live Deployment", expanded=False):
        st.markdown("""
        #### Modular Codebase Structure
        ```text
        ZeroTrust-ML-Framework/
        ├── app.py                              # Main Streamlit entry point & sidebar engine switcher
        ├── datasets/
        │   ├── kddcup99/                       # Legacy dataset used for duplicate audit
        │   ├── nsl-kdd/                        # KDDTrain+.txt & KDDTest+.txt
        │   └── unsw-nb15/                      # UNSW-NB15 training & testing datasets
        ├── models/
        │   ├── nsl_kdd_models.joblib           # Trained 4-algorithm bundle + preprocessor (NSL-KDD)
        │   └── unsw_nb15_models.joblib         # Trained 4-algorithm bundle + preprocessor (UNSW-NB15)
        ├── results/                            # Exported JSON evaluation metrics & benchmark charts
        └── src/
            ├── ml/
            │   ├── preprocess.py               # NSL-KDD schema enforcement & label mapping
            │   ├── unsw_preprocess.py          # UNSW-NB15 schema enforcement & feature pipeline
            │   ├── telemetry_mapper.py         # Live log -> 41 NSL-KDD sliding-window features
            │   ├── unsw_telemetry_mapper.py    # Live log -> 42 UNSW-NB15 flow features
            │   └── train_multidataset.py       # Multi-dataset training, evaluation & chart generator
            ├── zt_engine/
            │   └── policy_engine.py            # 5-Pillar Zero Trust PDP & Static RBAC baseline
            └── ui/
                ├── simulator_tab.py            # Live Attack Simulator, Custom Builder & Policy Sandbox
                ├── benchmarks_tab.py           # Cross-dataset & multi-algorithm benchmark dashboard
                └── notes_tab.py                # System architecture, functionality & build guide
        ```

        #### Build, Train & Run Commands
        ```bash
        # 1. Install dependencies
        pip install streamlit plotly scikit-learn xgboost lightgbm pandas numpy joblib matplotlib

        # 2. Train all 4 algorithms across NSL-KDD and UNSW-NB15 (generates models/ & results/)
        python -m src.ml.train_multidataset

        # 3. Launch the interactive web application
        streamlit run app.py
        ```

        #### Hosting & Public Deployment Notes
        * **GitHub + Streamlit Community Cloud:** Push `app.py`, `src/`, `datasets/nsl-kdd/`, `models/*.joblib`, `results/`, and a `requirements.txt` file to a GitHub repository and deploy directly via Streamlit Community Cloud for a shareable public URL.
        * **Cloud VM (Ubuntu / AWS EC2):** Run behind Nginx or expose port `8501` using `streamlit run app.py --server.port 8501 --server.address 0.0.0.0`.
        """)