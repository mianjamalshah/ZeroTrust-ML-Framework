import os
import urllib.request
from typing import Tuple, Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_kddcup99
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
NUMERIC_COLUMNS = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS]

ATTACK_CATEGORY_MAP: Dict[str, str] = {
    "normal": "Normal",
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "mailbomb": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "httptunnel": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

NSL_KDD_URLS = {
    "train": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "test": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}

def _clean_string_value(val: Any) -> str:
    if isinstance(val, bytes):
        val = val.decode("utf-8")
    text = str(val).strip()
    if text.startswith("b'") and text.endswith("'"):
        text = text[2:-1]
    elif text.startswith('b"') and text.endswith('"'):
        text = text[2:-1]
    return text.rstrip(".")

def enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].apply(_clean_string_value)
    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(np.float64)
    return out

def map_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    clean_raw = out["label"].apply(_clean_string_value).str.lower()
    out["raw_label"] = clean_raw
    out["attack_category"] = clean_raw.map(ATTACK_CATEGORY_MAP).fillna("Other_Attack")
    out["binary_label"] = (out["attack_category"] != "Normal").astype(int)
    out["activity_status"] = np.where(out["binary_label"] == 0, "Good", "Bad")
    return out

def audit_and_deduplicate_kdd99(kdd_csv_path: str = "datasets/kddcup99/kddcup99_10_percent.csv") -> Tuple[pd.DataFrame, Dict[str, int]]:
    if os.path.exists(kdd_csv_path):
        df = pd.read_csv(kdd_csv_path, low_memory=False)
    else:
        os.makedirs(os.path.dirname(kdd_csv_path), exist_ok=True)
        kdd = fetch_kddcup99(percent10=True, download_if_missing=True)
        df = pd.DataFrame(kdd.data, columns=kdd.feature_names)
        df["label"] = kdd.target
        df.to_csv(kdd_csv_path, index=False)

    total_rows = len(df)
    df = enforce_schema(df)
    df = map_labels(df)
    label_nunique = df.groupby(FEATURE_COLUMNS, dropna=False)["attack_category"].transform("nunique")
    conflicting_rows = int((label_nunique > 1).sum())
    df_clean = df[label_nunique == 1].copy()
    df_clean = df_clean.drop_duplicates(subset=FEATURE_COLUMNS).reset_index(drop=True)
    duplicates_removed = total_rows - len(df_clean)

    return df_clean, {
        "kdd99_raw_rows": total_rows,
        "conflicting_label_rows_removed": conflicting_rows,
        "duplicate_rows_removed": duplicates_removed,
        "kdd99_clean_unique_rows": len(df_clean),
    }

def load_nsl_kdd(nsl_dir: str = "datasets/nsl-kdd") -> Tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(nsl_dir, exist_ok=True)
    train_path = os.path.join(nsl_dir, "KDDTrain+.txt")
    test_path = os.path.join(nsl_dir, "KDDTest+.txt")
    cols = FEATURE_COLUMNS + ["label", "difficulty_level"]
    for split, path in [("train", train_path), ("test", test_path)]:
        if not os.path.exists(path):
            print(f"[INFO] Downloading NSL-KDD {split} set to {path}...")
            urllib.request.urlretrieve(NSL_KDD_URLS[split], path)
    train_df = pd.read_csv(train_path, names=cols)
    test_df = pd.read_csv(test_path, names=cols)
    return map_labels(enforce_schema(train_df)), map_labels(enforce_schema(test_df))

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS),
            ("num", StandardScaler(), NUMERIC_COLUMNS),
        ],
        remainder="drop",
    )

def prepare_datasets(use_nsl_kdd: bool = True, save_preprocessor_path: str = "models/preprocessor.joblib") -> Dict[str, Any]:
    _, kdd_audit = audit_and_deduplicate_kdd99()
    if use_nsl_kdd:
        try:
            train_df, test_df = load_nsl_kdd()
            dataset_name = "NSL-KDD (Official Train+ / Test+)"
        except Exception as exc:
            print(f"[WARN] Could not fetch NSL-KDD ({exc}). Falling back to deduplicated KDD99.")
            clean_kdd, _ = audit_and_deduplicate_kdd99()
            train_df, test_df = train_test_split(clean_kdd, test_size=0.25, random_state=42, stratify=clean_kdd["binary_label"])
            dataset_name = "Deduplicated KDD Cup 1999 (Stratified Split)"
    else:
        clean_kdd, _ = audit_and_deduplicate_kdd99()
        train_df, test_df = train_test_split(clean_kdd, test_size=0.25, random_state=42, stratify=clean_kdd["binary_label"])
        dataset_name = "Deduplicated KDD Cup 1999 (Stratified Split)"

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train_df[FEATURE_COLUMNS])
    X_test = preprocessor.transform(test_df[FEATURE_COLUMNS])
    feature_names_out = list(preprocessor.get_feature_names_out())

    os.makedirs(os.path.dirname(save_preprocessor_path), exist_ok=True)
    joblib.dump({"preprocessor": preprocessor, "feature_names_out": feature_names_out, "dataset_name": dataset_name}, save_preprocessor_path)

    return {
        "dataset_name": dataset_name, "kdd99_audit": kdd_audit,
        "train_df": train_df, "test_df": test_df,
        "X_train": X_train, "X_test": X_test,
        "y_train_bin": train_df["binary_label"].values, "y_test_bin": test_df["binary_label"].values,
        "y_train_multi": train_df["attack_category"].values, "y_test_multi": test_df["attack_category"].values,
        "feature_names_out": feature_names_out,
    }