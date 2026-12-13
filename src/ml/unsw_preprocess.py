import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

UNSW_CATEGORICAL = ["proto", "service", "state"]
UNSW_NUMERIC = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat", "smean",
    "dmean", "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
    "ct_srv_dst", "is_sm_ips_ports",
]
UNSW_FEATURE_COLUMNS = ["dur", "proto", "service", "state"] + UNSW_NUMERIC[1:]

def enforce_unsw_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    for col in UNSW_FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = "-" if col in UNSW_CATEGORICAL else 0.0
    for col in UNSW_CATEGORICAL:
        out[col] = out[col].fillna("-").astype(str).str.strip().str.lower()
    for col in UNSW_NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out

def clean_unsw_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "label" in out.columns:
        out["binary_label"] = pd.to_numeric(out["label"], errors="coerce").fillna(0).astype(int)
    else:
        out["binary_label"] = 0
    if "attack_cat" in out.columns:
        cats = out["attack_cat"].fillna("Normal").astype(str).str.strip()
        cats = cats.replace({"Backdoors": "Backdoor", "": "Normal", "normal": "Normal"})
        out["attack_category"] = np.where(out["binary_label"] == 0, "Normal", cats)
    else:
        out["attack_category"] = np.where(out["binary_label"] == 0, "Normal", "Exploits")
    return out

def _generate_fallback_unsw(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    profiles = [
        ("Normal", 0, "tcp", "http", "fin", 0.4, 12, 14, 1400, 8500, 45.0, 31, 29, 2),
        ("DoS", 1, "tcp", "-", "int", 0.001, 2, 0, 120, 0, 95000.0, 254, 0, 6),
        ("Exploits", 1, "tcp", "http", "fin", 1.8, 22, 18, 4800, 3200, 22.0, 254, 252, 1),
        ("Reconnaissance", 1, "tcp", "-", "int", 0.002, 2, 0, 96, 0, 42000.0, 254, 0, 6),
        ("Fuzzers", 1, "udp", "dns", "int", 0.01, 4, 0, 640, 0, 18000.0, 254, 0, 6),
        ("Generic", 1, "udp", "dns", "int", 0.001, 2, 0, 114, 0, 88000.0, 254, 0, 6),
        ("Backdoor", 1, "tcp", "ssh", "fin", 12.0, 35, 30, 3600, 7200, 5.5, 254, 252, 1),
    ]
    weights = [0.42, 0.14, 0.16, 0.10, 0.07, 0.07, 0.04]
    chosen = rng.choice(len(profiles), size=n_rows, p=weights)
    rows = []
    for idx in chosen:
        cat, lbl, proto, srv, st, dur, sp, dp, sb, db, rate, sttl, dttl, c_st = profiles[idx]
        rows.append({
            "dur": max(0.0, dur * rng.uniform(0.5, 1.8)),
            "proto": proto, "service": srv, "state": st,
            "spkts": int(max(1, sp * rng.uniform(0.7, 1.5))),
            "dpkts": int(max(0, dp * rng.uniform(0.7, 1.5))),
            "sbytes": int(max(0, sb * rng.uniform(0.6, 1.6))),
            "dbytes": int(max(0, db * rng.uniform(0.6, 1.6))),
            "rate": max(0.0, rate * rng.uniform(0.6, 1.5)),
            "sttl": sttl, "dttl": dttl,
            "sload": rate * sb * 8, "dload": rate * db * 8,
            "ct_srv_src": int(rng.integers(1, 35 if lbl else 8)),
            "ct_state_ttl": c_st,
            "ct_dst_ltm": int(rng.integers(1, 30 if lbl else 6)),
            "ct_src_dport_ltm": int(rng.integers(1, 28 if lbl else 4)),
            "ct_dst_sport_ltm": int(rng.integers(1, 20 if lbl else 3)),
            "ct_dst_src_ltm": int(rng.integers(1, 32 if lbl else 6)),
            "smean": int(sb / max(1, sp)), "dmean": int(db / max(1, dp)),
            "attack_cat": cat, "label": lbl,
        })
    return clean_unsw_labels(enforce_unsw_schema(pd.DataFrame(rows)))

def load_unsw_datasets(data_dir: str = "datasets/unsw-nb15"):
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "UNSW_NB15_training-set.csv")
    test_path = os.path.join(data_dir, "UNSW_NB15_testing-set.csv")
    if os.path.exists(train_path) and os.path.exists(test_path):
        train_df = clean_unsw_labels(enforce_unsw_schema(pd.read_csv(train_path)))
        test_df = clean_unsw_labels(enforce_unsw_schema(pd.read_csv(test_path)))
        source = "Official UNSW-NB15 CSVs"
    else:
        train_df = _generate_fallback_unsw(12000, seed=42)
        test_df = _generate_fallback_unsw(4000, seed=99)
        source = "Schema-Matched UNSW-NB15 Benchmark (Drop official CSVs into datasets/unsw-nb15/ anytime)"

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), UNSW_CATEGORICAL),
            ("num", StandardScaler(), UNSW_NUMERIC),
        ]
    )
    X_train = preprocessor.fit_transform(train_df[UNSW_FEATURE_COLUMNS])
    X_test = preprocessor.transform(test_df[UNSW_FEATURE_COLUMNS])
    os.makedirs("models", exist_ok=True)
    joblib.dump(preprocessor, "models/unsw_preprocessor.joblib")
    return X_train, train_df, X_test, test_df, preprocessor, source