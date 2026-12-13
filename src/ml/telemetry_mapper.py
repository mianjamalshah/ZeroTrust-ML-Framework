from typing import Optional
import numpy as np
import pandas as pd
from .preprocess import FEATURE_COLUMNS, enforce_schema

PORT_TO_SERVICE = {
    20: "ftp_data", 21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp",
    53: "domain_u", 80: "http", 110: "pop_3", 143: "imap4",
    443: "http", 445: "private", 3306: "sql_net", 3389: "private",
}

class TelemetryFeatureMapper:
    @staticmethod
    def approximate_tcp_flag(row: pd.Series) -> str:
        if "flag" in row and pd.notna(row["flag"]) and str(row["flag"]).strip():
            return str(row["flag"]).strip()
        status = str(row.get("flow_status", "ACCEPT")).upper()
        proto = str(row.get("protocol_type", "tcp")).lower()
        src_bytes = float(row.get("src_bytes", 0))
        dst_bytes = float(row.get("dst_bytes", 0))
        if status == "REJECT":
            return "REJ"
        if proto != "tcp":
            return "SF"
        if src_bytes == 0 and dst_bytes == 0:
            return "S0"
        if src_bytes > 0 and dst_bytes == 0:
            return "S0"
        return "SF"

    @staticmethod
    def infer_service(dst_port: int, protocol: str) -> str:
        if protocol.lower() == "icmp":
            return "ecr_i"
        return PORT_TO_SERVICE.get(int(dst_port), "private")

    def transform_logs(self, flow_logs: pd.DataFrame, auth_logs: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        df = flow_logs.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        n = len(df)

        def col_or_default(name, default):
            return df[name] if name in df.columns else pd.Series([default] * n, index=df.index)

        df["duration"] = pd.to_numeric(col_or_default("duration", 0), errors="coerce").fillna(0.0)
        df["protocol_type"] = col_or_default("protocol_type", "tcp").astype(str).str.lower()
        if "service" not in df.columns:
            df["service"] = [self.infer_service(p, pr) for p, pr in zip(col_or_default("dst_port", 80), df["protocol_type"])]
        df["flag"] = df.apply(self.approximate_tcp_flag, axis=1)
        df["src_bytes"] = pd.to_numeric(col_or_default("src_bytes", 0), errors="coerce").fillna(0.0)
        df["dst_bytes"] = pd.to_numeric(col_or_default("dst_bytes", 0), errors="coerce").fillna(0.0)
        df["land"] = (col_or_default("src_ip", "") == col_or_default("dst_ip", "0")).astype(int)
        df["wrong_fragment"] = pd.to_numeric(col_or_default("wrong_fragment", 0), errors="coerce").fillna(0.0)
        df["urgent"] = pd.to_numeric(col_or_default("urgent", 0), errors="coerce").fillna(0.0)

        content_cols = [
            "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell",
            "su_attempted", "num_root", "num_file_creations", "num_shells",
            "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
        ]
        for col in content_cols:
            if col not in df.columns:
                df[col] = 0

        if auth_logs is not None and not auth_logs.empty and "src_ip" in auth_logs.columns:
            a = auth_logs.copy()
            for opt in ["hot", "num_compromised", "num_file_creations", "num_shells", "num_access_files"]:
                if opt not in a.columns:
                    a[opt] = 0
            agg = a.groupby("src_ip", as_index=False).agg(
                num_failed_logins=("failed_login", "sum"),
                logged_in=("login_success", "max"),
                root_shell=("root_shell", "max"),
                su_attempted=("su_attempted", "max"),
                is_guest_login=("guest_login", "max"),
                hot=("hot", "max"),
                num_compromised=("num_compromised", "max"),
                num_file_creations=("num_file_creations", "max"),
                num_shells=("num_shells", "max"),
                num_access_files=("num_access_files", "max"),
            )
            df = df.drop(columns=list(agg.columns.drop("src_ip"))).merge(agg, on="src_ip", how="left")
            for col in agg.columns.drop("src_ip"):
                df[col] = df[col].fillna(0)

        timestamps = df["timestamp"].values
        dst_ips = col_or_default("dst_ip", "10.0.0.1").astype(str).values
        services, flags = df["service"].astype(str).values, df["flag"].astype(str).values
        serror_flags, rerror_flags = {"S0", "S1", "S2", "S3"}, {"REJ"}

        count_arr, srv_count_arr = np.zeros(n), np.zeros(n)
        serr, srv_serr, rerr, srv_rerr = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        same_srv, diff_srv, srv_diff_host = np.zeros(n), np.zeros(n), np.zeros(n)

        left, two_sec = 0, np.timedelta64(2, "s")
        for i in range(n):
            while timestamps[i] - timestamps[left] > two_sec:
                left += 1
            win = slice(left, i + 1)
            w_dst, w_srv, w_flg = dst_ips[win], services[win], flags[win]
            sh_m, ss_m = (w_dst == dst_ips[i]), (w_srv == services[i])
            c, sc = int(sh_m.sum()), int(ss_m.sum())
            count_arr[i], srv_count_arr[i] = c, sc
            if c > 0:
                hf, hs = w_flg[sh_m], w_srv[sh_m]
                serr[i] = np.mean([f in serror_flags for f in hf])
                rerr[i] = np.mean([f in rerror_flags for f in hf])
                same_srv[i] = np.mean(hs == services[i])
                diff_srv[i] = 1.0 - same_srv[i]
            if sc > 0:
                sf, sh = w_flg[ss_m], w_dst[ss_m]
                srv_serr[i] = np.mean([f in serror_flags for f in sf])
                srv_rerr[i] = np.mean([f in rerror_flags for f in sf])
                srv_diff_host[i] = np.mean(sh != dst_ips[i])

        df["count"], df["srv_count"] = count_arr, srv_count_arr
        df["serror_rate"], df["srv_serror_rate"] = serr, srv_serr
        df["rerror_rate"], df["srv_rerror_rate"] = rerr, srv_rerr
        df["same_srv_rate"], df["diff_srv_rate"], df["srv_diff_host_rate"] = same_srv, diff_srv, srv_diff_host

        src_ports = pd.to_numeric(col_or_default("src_port", 50000), errors="coerce").fillna(50000).values
        dh_cnt, dh_scnt, dh_ssrv, dh_dsrv = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        dh_ssport, dh_sdhost, dh_serr, dh_sserr, dh_rerr, dh_srerr = [np.zeros(n) for _ in range(6)]

        for i in range(n):
            hw = slice(max(0, i - 99), i + 1)
            h_dst, h_srv, h_flg, h_sp = dst_ips[hw], services[hw], flags[hw], src_ports[hw]
            sh = h_dst == dst_ips[i]
            hc = int(sh.sum())
            dh_cnt[i] = hc
            if hc > 0:
                ssrv, sflg, ssp = h_srv[sh], h_flg[sh], h_sp[sh]
                same_s = ssrv == services[i]
                hsc = int(same_s.sum())
                dh_scnt[i], dh_ssrv[i], dh_dsrv[i] = hsc, hsc / hc, 1.0 - (hsc / hc)
                dh_ssport[i] = np.mean(ssp == src_ports[i])
                dh_serr[i] = np.mean([f in serror_flags for f in sflg])
                dh_rerr[i] = np.mean([f in rerror_flags for f in sflg])
                if hsc > 0:
                    dh_sserr[i] = np.mean([f in serror_flags for f in sflg[same_s]])
                    dh_srerr[i] = np.mean([f in rerror_flags for f in sflg[same_s]])
            ssa = h_srv == services[i]
            if ssa.sum() > 0:
                dh_sdhost[i] = np.mean(h_dst[ssa] != dst_ips[i])

        df["dst_host_count"], df["dst_host_srv_count"] = dh_cnt, dh_scnt
        df["dst_host_same_srv_rate"], df["dst_host_diff_srv_rate"] = dh_ssrv, dh_dsrv
        df["dst_host_same_src_port_rate"], df["dst_host_srv_diff_host_rate"] = dh_ssport, dh_sdhost
        df["dst_host_serror_rate"], df["dst_host_srv_serror_rate"] = dh_serr, dh_sserr
        df["dst_host_rerror_rate"], df["dst_host_srv_rerror_rate"] = dh_rerr, dh_srerr
        return enforce_schema(df[FEATURE_COLUMNS])