import os
import time
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.ml.preprocess import FEATURE_COLUMNS, map_labels, enforce_schema
from src.zt_engine.policy_engine import AccessRequestContext

SCENARIOS = {
    "1. Normal Enterprise HTTPS Session (Benign -> ALLOW)": {
        "summary": "Authenticated developer accessing an internal HTTPS application from a compliant corporate laptop.",
        "user": "alice.smith@corp.cloud", "role": "developer", "mfa": True, "device": True, "geo": False, "resource": "high",
        "flows": [
            {"src_ip": "10.10.1.25", "dst_ip": "10.10.2.10", "src_port": 51420 + i, "dst_port": 443,
             "protocol_type": "tcp", "service": "http", "flag": "SF", "duration": 3, "src_bytes": 540, "dst_bytes": 4200, "ms_offset": i * 500}
            for i in range(8)
        ],
        "auth": [{"src_ip": "10.10.1.25", "failed_login": 0, "login_success": 1, "root_shell": 0, "su_attempted": 0, "guest_login": 0}],
    },
    "2. Neptune TCP SYN Flood (DoS -> DENY & ISOLATE)": {
        "summary": "110 rapid half-open TCP SYN packets (src_bytes=0, flag=S0) saturating the cloud gateway inside a 2-second window.",
        "user": "svc-gateway@corp.cloud", "role": "analyst", "mfa": True, "device": True, "geo": True, "resource": "medium",
        "flows": [
            {"src_ip": "198.51.100.77", "dst_ip": "10.10.2.10", "src_port": 40000 + i, "dst_port": 8080,
             "protocol_type": "tcp", "service": "private", "flag": "S0", "duration": 0, "src_bytes": 0, "dst_bytes": 0, "ms_offset": i * 10}
            for i in range(110)
        ],
        "auth": [],
    },
    "3. ICMP Smurf Amplification Flood (DoS -> DENY & ISOLATE)": {
        "summary": "High-volume ICMP echo broadcast flood (service=ecr_i, 1032-byte payloads) targeting internal infrastructure.",
        "user": "net-monitor@corp.cloud", "role": "analyst", "mfa": True, "device": True, "geo": True, "resource": "high",
        "flows": [
            {"src_ip": "198.51.100.88", "dst_ip": "10.10.2.10", "src_port": 0, "dst_port": 0,
             "protocol_type": "icmp", "service": "ecr_i", "flag": "SF", "duration": 0, "src_bytes": 1032, "dst_bytes": 0, "ms_offset": i * 12}
            for i in range(60)
        ],
        "auth": [],
    },
    "4. Nmap / Satan Multi-Port Sweep (Probe -> DENY & ISOLATE)": {
        "summary": "External intruder sweeping 105 distinct ports with rejected handshakes (flag=REJ, src_bytes=0) from an unmanaged device.",
        "user": "contractor.bob@vendor.io", "role": "contractor", "mfa": False, "device": False, "geo": True, "resource": "low",
        "flows": [
            {"src_ip": "192.0.2.44", "dst_ip": "10.10.2.20", "src_port": 55000, "dst_port": 1000 + i,
             "protocol_type": "tcp", "service": "private", "flag": "REJ", "duration": 0, "src_bytes": 0, "dst_bytes": 0, "ms_offset": i * 12}
            for i in range(105)
        ],
        "auth": [],
    },
    "5. Compromised Admin SSH Brute-Force & Rootkit (R2L/U2R -> DENY & ISOLATE)": {
        "summary": "Attacker uses stolen Admin credentials from an untrusted IP, triggers 8 failed logins, accesses sensitive files (hot=8), and spawns a root shell.",
        "user": "admin.root@corp.cloud", "role": "admin", "mfa": True, "device": True, "geo": True, "resource": "critical",
        "flows": [
            {"src_ip": "203.0.113.99", "dst_ip": "10.10.2.15", "src_port": 60112, "dst_port": 22,
             "protocol_type": "tcp", "service": "telnet", "flag": "SF", "duration": 45, "src_bytes": 2600, "dst_bytes": 5400, "ms_offset": i * 150}
            for i in range(12)
        ],
        "auth": [{"src_ip": "203.0.113.99", "failed_login": 8, "login_success": 1, "root_shell": 1, "su_attempted": 1,
                  "guest_login": 0, "hot": 8, "num_compromised": 4, "num_shells": 2, "num_file_creations": 3}],
    },
}

CUSTOM_PRESETS = {
    "Custom / Blank (Start from Scratch)": {
        "proto": "tcp", "service": "http", "flag": "SF", "port_mode": "Single Target Port",
        "src_bytes": 500, "dst_bytes": 2000, "duration": 2, "pkts": 10,
        "failed": 0, "hot": 0, "root": False,
        "role": "developer", "mfa": True, "device": True, "geo": False, "resource": "medium",
    },
    "Template: Volumetric SYN Flood (DoS)": {
        "proto": "tcp", "service": "private", "flag": "S0", "port_mode": "Single Target Port",
        "src_bytes": 0, "dst_bytes": 0, "duration": 0, "pkts": 115,
        "failed": 0, "hot": 0, "root": False,
        "role": "analyst", "mfa": True, "device": True, "geo": True, "resource": "high",
    },
    "Template: Stealth Multi-Port Reconnaissance (Probe)": {
        "proto": "tcp", "service": "private", "flag": "REJ", "port_mode": "Sequential Multi-Port Sweep",
        "src_bytes": 0, "dst_bytes": 0, "duration": 0, "pkts": 105,
        "failed": 0, "hot": 0, "root": False,
        "role": "contractor", "mfa": False, "device": False, "geo": True, "resource": "low",
    },
    "Template: Insider Privilege Escalation & Rootkit (U2R)": {
        "proto": "tcp", "service": "telnet", "flag": "SF", "port_mode": "Single Target Port",
        "src_bytes": 2800, "dst_bytes": 6200, "duration": 40, "pkts": 12,
        "failed": 9, "hot": 10, "root": True,
        "role": "admin", "mfa": True, "device": True, "geo": True, "resource": "critical",
    },
}

def _run_stream(flows_df, auth_df, meta, predictor, mapper, zt_engine, delay):
    features_df = mapper.transform_logs(flows_df, auth_df)
    preds = predictor.predict_features(features_df)
    _animate_predictions(flows_df, preds, meta, zt_engine, delay)

def _animate_predictions(flows_df, preds, meta, zt_engine, delay):
    progress = st.progress(0)
    chart_slot, verdict_slot, table_slot = st.empty(), st.empty(), st.empty()
    history = []
    step = max(1, len(preds) // 35)

    for i in range(len(preds)):
        p = preds[i]
        ctx = AccessRequestContext(
            user_id=meta["user"], role=meta["role"], mfa_verified=meta["mfa"],
            device_compliant=meta["device"], geo_anomaly=meta["geo"],
            resource_sensitivity=meta["resource"],
            behavioural_risk_score=p["behavioural_risk_score"],
            activity_status=p["activity_status"],
            threat_category=p["threat_category"],
            ml_explanation=p["explanation"],
        )
        zt_res = zt_engine.evaluate_zero_trust(ctx)
        history.append({
            "Packet": i + 1,
            "Flow": f"{flows_df.loc[i, 'src_ip']} -> :{flows_df.loc[i, 'dst_port']}",
            "ML Status": p["activity_status"],
            "Threat Class": p["threat_category"],
            "ML Risk": p["behavioural_risk_score"],
            "Zero Trust Risk": zt_res["composite_risk_score"],
            "Zero Trust Action": zt_res["decision"],
            "RBAC Action": zt_res["rbac_baseline"]["decision"],
        })
        if i % step == 0 or i == len(preds) - 1:
            hdf = pd.DataFrame(history)
            fig = px.line(hdf, x="Packet", y=["ML Risk", "Zero Trust Risk"],
                          title="Real-Time Risk Escalation Across Sliding Window", range_y=[0, 105], markers=True)
            fig.add_hline(y=35, line_dash="dash", line_color="orange", annotation_text="Step-Up MFA (35)")
            fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Deny & Isolate (70)")
            chart_slot.plotly_chart(fig, use_container_width=True)
            progress.progress((i + 1) / len(preds))
            if delay > 0:
                time.sleep(delay)

    attacker_ip = flows_df.iloc[-1]["src_ip"]
    with verdict_slot.container():
        if "DENY" in zt_res["decision"]:
            st.error(f"🚨 **INTRUSION CONTAINED — SESSION TERMINATED & IP QUARANTINED:** Source `{attacker_ip}` isolated at Zero Trust Risk **{zt_res['composite_risk_score']}/100**.")
        elif "STEP-UP" in zt_res["decision"]:
            st.warning(f"⚠️ **SUSPICIOUS ACTIVITY — STEP-UP MFA REQUIRED:** Session `{attacker_ip}` challenged for hardware MFA verification.")
        else:
            st.success(f"✅ **VERIFIED BENIGN SESSION:** Source `{attacker_ip}` permitted under continuous telemetry monitoring.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ML Classification", f"{zt_res['ml_telemetry']['activity_status']} ({zt_res['ml_telemetry']['threat_category']})")
        m2.metric("ML Behavioural Risk", f"{zt_res['ml_telemetry']['behavioural_risk_score']}/100")
        m3.metric("Composite ZT Risk", f"{zt_res['composite_risk_score']}/100")
        m4.metric("Zero Trust Verdict", zt_res["decision"])

        c1, c2 = st.columns(2)
        c1.info(f"**Zero Trust PDP:** `{zt_res['decision']}` — {zt_res['action_detail']}")
        c2.warning(f"**Traditional RBAC:** `{zt_res['rbac_baseline']['decision']}` — {zt_res['rbac_baseline']['reason']}")
        st.caption(f"**AI Explainability Driver:** {zt_res['ml_telemetry']['explanation']}")

    table_slot.dataframe(pd.DataFrame(history).tail(12), use_container_width=True)

def render_simulator_tab(mapper, predictor, zt_engine):
    st.subheader("🚨 Real-Time Intruder & Attack Stream Simulator")
    c1, c2 = st.columns([3, 1])
    with c1:
        selected = st.selectbox("Select Attack / Traffic Scenario:", list(SCENARIOS.keys()))
    with c2:
        delay = st.slider("Replay Delay (sec)", 0.0, 0.2, 0.03, 0.01)

    sc = SCENARIOS[selected]
    st.caption(f"**Scenario Details:** {sc['summary']}")

    b1, b2 = st.columns(2)
    if b1.button("▶️ Launch Selected Attack Simulation", type="primary"):
        base_t = datetime.now()
        rows = []
        for idx, f in enumerate(sc["flows"]):
            r = dict(f)
            offset = r.pop("ms_offset", idx * 50)
            r["timestamp"] = base_t + timedelta(milliseconds=offset)
            rows.append(r)
        flows_df = pd.DataFrame(rows)
        auth_df = pd.DataFrame(sc["auth"]) if sc["auth"] else pd.DataFrame()
        if not auth_df.empty:
            auth_df["timestamp"] = base_t
        _run_stream(flows_df, auth_df, sc, predictor, mapper, zt_engine, delay)

    if b2.button("🎲 Replay Live Unseen Intruders from NSL-KDD Test+"):
        test_file = "datasets/nsl-kdd/KDDTest+.txt"
        if os.path.exists(test_file):
            cols = FEATURE_COLUMNS + ["label", "difficulty_level"]
            raw = pd.read_csv(test_file, names=cols)
            labeled = map_labels(enforce_schema(raw))
            sample = pd.concat([
                labeled[labeled["attack_category"] == "Normal"].sample(10, random_state=42),
                labeled[labeled["attack_category"] == "DoS"].sample(10, random_state=42),
                labeled[labeled["attack_category"] == "Probe"].sample(10, random_state=42),
                labeled[labeled["attack_category"].isin(["R2L", "U2R"])].sample(10, random_state=42),
            ]).reset_index(drop=True)
            preds = predictor.predict_features(sample[FEATURE_COLUMNS])
            flows_stub = pd.DataFrame({
                "src_ip": [f"198.51.100.{10+i}" for i in range(len(sample))],
                "dst_port": [443 if s == "http" else 22 if s == "ssh" else 8080 for s in sample["service"]],
            })
            meta = {"user": "live-stream@corp.cloud", "role": "admin", "mfa": True, "device": True, "geo": True, "resource": "critical"}
            _animate_predictions(flows_stub, preds, meta, zt_engine, delay)
        else:
            st.warning("NSL-KDD test file not found in datasets/nsl-kdd/KDDTest+.txt.")

    with st.expander("🧪 Custom Intruder Attack Builder (Craft & Test Your Own Attack)", expanded=True):
        preset_name = st.selectbox("Load Starting Blueprint (Optional — customize any field below):", list(CUSTOM_PRESETS.keys()))
        pr = CUSTOM_PRESETS[preset_name]

        st.markdown("**1. Network Telemetry & Packet Signature**")
        cc1, cc2, cc3 = st.columns(3)
        protos = ["tcp", "icmp", "udp"]
        services = ["private", "ecr_i", "http", "telnet", "ssh", "ftp"]
        flags = ["S0", "REJ", "SF", "RSTR"]
        port_modes = ["Single Target Port", "Sequential Multi-Port Sweep"]

        c_proto = cc1.selectbox("Protocol", protos, index=protos.index(pr["proto"]))
        c_service = cc1.selectbox("Target Service", services, index=services.index(pr["service"]))
        c_flag = cc1.selectbox("TCP Flag", flags, index=flags.index(pr["flag"]))
        c_port_mode = cc1.selectbox("Port Targeting Behaviour", port_modes, index=port_modes.index(pr["port_mode"]))

        c_src_bytes = cc2.number_input("Source Bytes / Packet", min_value=0, max_value=100000, value=pr["src_bytes"])
        c_dst_bytes = cc2.number_input("Destination Bytes / Packet", min_value=0, max_value=100000, value=pr["dst_bytes"])
        c_duration = cc2.number_input("Session Duration (sec)", min_value=0, max_value=300, value=pr["duration"])
        c_pkts = cc2.slider("Burst Packet Count (inside 2s window)", 1, 150, pr["pkts"])

        c_failed = cc3.number_input("Failed Login Attempts", min_value=0, max_value=20, value=pr["failed"])
        c_hot = cc3.number_input("Hot / Sensitive File Accesses", min_value=0, max_value=30, value=pr["hot"])
        c_root = cc3.checkbox("Root Shell Escalation (U2R)", value=pr["root"])
        c_attacker_ip = cc3.text_input("Simulated Attacker IP", value="203.0.113.200")

        st.markdown("**2. Zero Trust Identity, Device & Resource Context**")
        zc1, zc2, zc3 = st.columns(3)
        roles = ["admin", "developer", "analyst", "contractor"]
        resources = ["low", "medium", "high", "critical"]
        z_role = zc1.selectbox("Compromised / Active Role", roles, index=roles.index(pr["role"]))
        z_resource = zc1.selectbox("Target Resource Sensitivity", resources, index=resources.index(pr["resource"]))
        z_mfa = zc2.checkbox("Initial MFA Verified", value=pr["mfa"])
        z_device = zc2.checkbox("Managed & Compliant Device", value=pr["device"])
        z_geo = zc3.checkbox("Anomalous Geo / Untrusted IP", value=pr["geo"])

        if st.button("🚀 Launch Custom Intruder Attack", type="primary"):
            base_t = datetime.now()
            flows_df = pd.DataFrame([
                {
                    "timestamp": base_t + timedelta(milliseconds=i * 10),
                    "src_ip": c_attacker_ip,
                    "dst_ip": "10.10.2.10",
                    "src_port": 45000 + i,
                    "dst_port": (1000 + i) if c_port_mode == "Sequential Multi-Port Sweep" else (22 if c_service in {"ssh", "telnet"} else 8080),
                    "protocol_type": c_proto,
                    "service": c_service,
                    "flag": c_flag,
                    "duration": c_duration,
                    "src_bytes": c_src_bytes,
                    "dst_bytes": c_dst_bytes,
                }
                for i in range(c_pkts)
            ])
            auth_df = pd.DataFrame([{
                "timestamp": base_t,
                "src_ip": c_attacker_ip,
                "failed_login": c_failed,
                "login_success": 1 if (c_root or c_hot > 0) else 0,
                "root_shell": int(c_root),
                "su_attempted": int(c_root),
                "guest_login": 0,
                "hot": c_hot,
                "num_compromised": c_hot // 2,
                "num_shells": int(c_root),
                "num_file_creations": int(c_root),
            }])
            meta = {
                "user": f"{z_role}.session@corp.cloud",
                "role": z_role,
                "mfa": z_mfa,
                "device": z_device,
                "geo": z_geo,
                "resource": z_resource,
            }
            _run_stream(flows_df, auth_df, meta, predictor, mapper, zt_engine, delay)

def render_sandbox_tab(zt_engine):
    st.subheader("🎛️ Interactive 5-Pillar Zero Trust Policy Sandbox")
    left, right = st.columns([1, 1])
    with left:
        role = st.selectbox("1. User Role (Identity)", ["admin", "developer", "analyst", "contractor"])
        mfa = st.checkbox("Initial MFA Completed", value=True)
        device = st.checkbox("2. Compliant Corporate Device (EDR Active)", value=True)
        geo = st.checkbox("3. Anomalous Geolocation / Untrusted IP", value=False)
        resource = st.selectbox("4. Target Resource Sensitivity", ["low", "medium", "high", "critical"], index=2)
        behav = st.slider("5. XGBoost Behavioural Risk Score (0–100)", 0.0, 100.0, 52.0)
        threat = st.selectbox("Detected Threat Category", ["Normal", "Probe", "DoS", "R2L", "U2R"])
        step_up = st.checkbox("✅ Simulate User Passing Step-Up Hardware MFA Challenge", value=False)

    ctx = AccessRequestContext(
        user_id="sandbox.user@corp.cloud", role=role, mfa_verified=mfa,
        device_compliant=device, geo_anomaly=geo, resource_sensitivity=resource,
        behavioural_risk_score=behav, activity_status="Bad" if behav >= 50 else "Good",
        threat_category=threat, ml_explanation="Interactive sandbox parameter configuration.",
    )
    res = zt_engine.evaluate_zero_trust(ctx, step_up_passed=step_up)

    with right:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=res["composite_risk_score"],
            title={"text": f"Verdict: {res['decision']}"},
            gauge={"axis": {"range": [0, 100]},
                   "steps": [{"range": [0, 35], "color": "#d4edda"},
                             {"range": [35, 70], "color": "#fff3cd"},
                             {"range": [70, 100], "color": "#f8d7da"}]}
        ))
        gauge.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
        st.plotly_chart(gauge, use_container_width=True)
        p_df = pd.DataFrame({"Zero Trust Pillar": list(res["pillar_scores"].keys()), "Raw Pillar Risk": list(res["pillar_scores"].values())})
        bar = px.bar(p_df, x="Raw Pillar Risk", y="Zero Trust Pillar", orientation="h", range_x=[0, 100], title="Individual Pillar Risk Contributions")
        bar.update_layout(height=240, margin=dict(t=35, b=10, l=10, r=10))
        st.plotly_chart(bar, use_container_width=True)
        st.info(f"**Enforcement Action:** {res['action_detail']}")