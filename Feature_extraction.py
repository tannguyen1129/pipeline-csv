"""Feature extraction for CIC-IoT style PCAPs (window=10 packets).

This version is **self-contained** (no scapy / Supporting_functions dependency)
and extends the previous extractor with extra signals that help separate
attack families (DDOS/DOS/MIRAI/RECON/SPOOFING/WEB_ATTACK/BRUTEFORCE).

Design goals:
  - Stable schema (fixed column order, numeric types)
  - Fast on CPU (dpkt only)
  - Robust to parse failures (best-effort, never crash the whole run)

Notes:
  - 1 row = 10 packets window, like your current pipeline.
  - Context features (1s/5s) are computed **within each processed file**.
    If you split pcaps and process chunks in parallel, context will reset per chunk.
"""

from __future__ import annotations

import binascii
import os
import socket
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import dpkt
import numpy as np
import pandas as pd


def _safe_div(a, b) -> float:
    return float(a) / float(b) if b not in (0, 0.0, None) else 0.0


def _pct(arr, q) -> float:
    if len(arr) == 0:
        return 0.0
    return float(np.percentile(np.asarray(arr, dtype=float), q))


def _entropy_bytes(b: bytes) -> float:
    if not b:
        return 0.0
    data = np.frombuffer(b, dtype=np.uint8)
    if data.size == 0:
        return 0.0
    counts = np.bincount(data, minlength=256).astype(float)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _entropy_str(s: str) -> float:
    if not s:
        return 0.0
    return _entropy_bytes(s.encode("utf-8", errors="ignore"))


def _ip_to_str(ip_bytes) -> str:
    try:
        return socket.inet_ntoa(ip_bytes)
    except Exception:
        return ""


def _crc32_u32(s: str) -> int:
    # stable hash for ML (unlike Python built-in hash)
    if not s:
        return 0
    return int(binascii.crc32(s.encode("utf-8", errors="ignore")) & 0xFFFFFFFF)


def _is_http_port(sport: int, dport: int) -> bool:
    return sport == 80 or dport == 80


def _is_https_port(sport: int, dport: int) -> bool:
    return sport == 443 or dport == 443


def _is_dns_port(sport: int, dport: int) -> bool:
    return sport == 53 or dport == 53


def _is_dhcp_port(sport: int, dport: int) -> bool:
    return (sport, dport) in [(67, 68), (68, 67)]


def _is_telnet_port(sport: int, dport: int) -> bool:
    return sport == 23 or dport == 23


def _is_ssh_port(sport: int, dport: int) -> bool:
    return sport == 22 or dport == 22


def _is_smtp_port(sport: int, dport: int) -> bool:
    return sport == 25 or dport == 25


def _is_irc_port(sport: int, dport: int) -> bool:
    # common IRC ports (plaintext + TLS)
    return sport in (194, 6667, 6697) or dport in (194, 6667, 6697)


def _is_mqtt_port(sport: int, dport: int) -> bool:
    return sport == 1883 or dport == 1883


def _is_coap_port(sport: int, dport: int) -> bool:
    return sport == 5683 or dport == 5683


def _is_ftp_port(sport: int, dport: int) -> bool:
    return sport == 21 or dport == 21


def _tls_probe(payload: bytes) -> Tuple[int, int]:
    """Return (tls_record_type, tls_handshake_type) or (0,0) if not TLS."""
    # TLS record header: 5 bytes
    #  content_type(1) | version(2) | length(2)
    if not payload or len(payload) < 6:
        return (0, 0)
    ct = payload[0]
    # record types: 20 change_cipher_spec, 21 alert, 22 handshake, 23 application_data
    if ct not in (20, 21, 22, 23):
        return (0, 0)
    # TLS major version usually 3
    if payload[1] != 3:
        return (0, 0)
    hs_type = 0
    if ct == 22 and len(payload) >= 6:
        hs_type = payload[5]  # handshake type after record header
    return (int(ct), int(hs_type))


@dataclass
class _CtxEventDst:
    t: float
    src_ip: str
    src_port: int
    dst_port: int
    syn_cnt: int
    http_req_cnt: int


@dataclass
class _CtxEventSrc:
    t: float
    dst_ip: str
    dst_port: int
    rst_cnt: int
    tcp_syn_attempt: int
    tcp_handshake_success: int


class ContextTracker:
    """Lightweight 1s/5s context counters to separate floods/recon/bruteforce."""

    def __init__(self, win_short: float = 1.0, win_long: float = 5.0):
        self.win_short = float(win_short)
        self.win_long = float(win_long)
        self.dst_map: Dict[str, Deque[_CtxEventDst]] = defaultdict(deque)
        self.src_map: Dict[str, Deque[_CtxEventSrc]] = defaultdict(deque)

    def _prune_dst(self, dst_ip: str, now: float) -> None:
        dq = self.dst_map[dst_ip]
        cutoff = now - self.win_long
        while dq and dq[0].t < cutoff:
            dq.popleft()

    def _prune_src(self, src_ip: str, now: float) -> None:
        dq = self.src_map[src_ip]
        cutoff = now - self.win_long
        while dq and dq[0].t < cutoff:
            dq.popleft()

    def update(
        self,
        now: float,
        src_ip: str,
        src_port: int,
        dst_ip: str,
        dst_port: int,
        syn_cnt: int,
        rst_cnt: int,
        http_req_cnt: int,
        tcp_handshake_success: int,
        proto_is_tcp: int,
    ) -> None:
        if not src_ip or not dst_ip:
            return

        # dst-centric
        self._prune_dst(dst_ip, now)
        self.dst_map[dst_ip].append(
            _CtxEventDst(
                t=now,
                src_ip=src_ip,
                src_port=int(src_port),
                dst_port=int(dst_port),
                syn_cnt=int(syn_cnt),
                http_req_cnt=int(http_req_cnt),
            )
        )

        # src-centric
        self._prune_src(src_ip, now)
        tcp_syn_attempt = 1 if (proto_is_tcp == 1 and syn_cnt > 0) else 0
        self.src_map[src_ip].append(
            _CtxEventSrc(
                t=now,
                dst_ip=dst_ip,
                dst_port=int(dst_port),
                rst_cnt=int(rst_cnt),
                tcp_syn_attempt=int(tcp_syn_attempt),
                tcp_handshake_success=int(tcp_handshake_success),
            )
        )

    def _recent_dst(self, dst_ip: str, now: float, win: float) -> List[_CtxEventDst]:
        if dst_ip not in self.dst_map:
            return []
        cutoff = now - win
        return [e for e in self.dst_map[dst_ip] if e.t >= cutoff]

    def _recent_src(self, src_ip: str, now: float, win: float) -> List[_CtxEventSrc]:
        if src_ip not in self.src_map:
            return []
        cutoff = now - win
        return [e for e in self.src_map[src_ip] if e.t >= cutoff]

    def features(self, now: float, src_ip: str, dst_ip: str) -> Dict[str, float]:
        out: Dict[str, float] = {}

        # dst 1s
        d1 = self._recent_dst(dst_ip, now, self.win_short)
        out["dst_1s_conn_cnt"] = float(len(d1))
        out["dst_1s_unique_src"] = float(len({e.src_ip for e in d1}))
        out["dst_1s_unique_srcport"] = float(len({(e.src_ip, e.src_port) for e in d1}))
        out["dst_1s_unique_dstport"] = float(len({e.dst_port for e in d1}))
        out["dst_1s_syn_cnt_total"] = float(sum(e.syn_cnt for e in d1))
        out["dst_1s_http_req_cnt"] = float(sum(e.http_req_cnt for e in d1))

        # dst 5s
        d5 = self._recent_dst(dst_ip, now, self.win_long)
        out["dst_5s_conn_cnt"] = float(len(d5))
        out["dst_5s_unique_src"] = float(len({e.src_ip for e in d5}))
        out["dst_5s_unique_srcport"] = float(len({(e.src_ip, e.src_port) for e in d5}))
        out["dst_5s_unique_dstport"] = float(len({e.dst_port for e in d5}))
        out["dst_5s_syn_cnt_total"] = float(sum(e.syn_cnt for e in d5))
        out["dst_5s_http_req_cnt"] = float(sum(e.http_req_cnt for e in d5))

        # src 1s
        s1 = self._recent_src(src_ip, now, self.win_short)
        out["src_1s_conn_cnt"] = float(len(s1))
        out["src_1s_unique_dst"] = float(len({e.dst_ip for e in s1}))
        out["src_1s_unique_dstport"] = float(len({e.dst_port for e in s1}))
        out["src_1s_rst_cnt_total"] = float(sum(e.rst_cnt for e in s1))
        attempts = sum(e.tcp_syn_attempt for e in s1)
        fails = sum(1 for e in s1 if e.tcp_syn_attempt == 1 and e.tcp_handshake_success == 0)
        out["src_1s_fail_handshake_ratio"] = float(_safe_div(fails, attempts))

        # src 5s
        s5 = self._recent_src(src_ip, now, self.win_long)
        out["src_5s_conn_cnt"] = float(len(s5))
        out["src_5s_unique_dst"] = float(len({e.dst_ip for e in s5}))
        out["src_5s_unique_dstport"] = float(len({e.dst_port for e in s5}))
        out["src_5s_rst_cnt_total"] = float(sum(e.rst_cnt for e in s5))
        attempts5 = sum(e.tcp_syn_attempt for e in s5)
        fails5 = sum(1 for e in s5 if e.tcp_syn_attempt == 1 and e.tcp_handshake_success == 0)
        out["src_5s_fail_handshake_ratio"] = float(_safe_div(fails5, attempts5))

        return out


_SQLI_PATTERNS = [
    "' or '1'='1",
    '" or "1"="1',
    "union select",
    "information_schema",
    "sleep(",
    "benchmark(",
    "waitfor delay",
    "or 1=1",
    "and 1=1",
    "../",
    "%27",
    "%22",
    "%3d",
    "%2f%2f",
]


class Feature_extraction:
    """Extract window-based tabular features."""

    WINDOW_SIZE = 10

    def __init__(self):
        self.ctx = ContextTracker(win_short=1.0, win_long=5.0)

    # ---------------------------
    # Schema (stable column order)
    # ---------------------------
    COLUMNS = [
        # metadata (keep for debugging; drop these for training)
        "flow_id",
        "ts_start",
        "ts_end",
        "src_ip",
        "dst_ip",
        "src_ip_hash",
        "dst_ip_hash",
        "src_port",
        "dst_port",
        "ip_proto",
        "pcap_file",
        # basic flow stats
        "flow_duration",
        "tot_pkts",
        "tot_bytes",
        "tot_fwd_pkts",
        "tot_bwd_pkts",
        "tot_fwd_bytes",
        "tot_bwd_bytes",
        "fwd_bwd_bytes_ratio",
        "fwd_bwd_pkts_ratio",
        "bytes_per_pkt",
        "flow_pkts_per_sec",
        "flow_bytes_per_sec",
        # pkt len stats
        "pkt_len_min",
        "pkt_len_max",
        "pkt_len_mean",
        "pkt_len_std",
        "pkt_len_var",
        "pkt_len_median",
        "pkt_len_p10",
        "pkt_len_p25",
        "pkt_len_p75",
        "pkt_len_p90",
        "pkt_len_p95",
        "pkt_len_p99",
        "pkt_len_iqr",
        # directional pkt lens
        "fwd_pkt_len_min",
        "fwd_pkt_len_max",
        "fwd_pkt_len_mean",
        "fwd_pkt_len_std",
        "fwd_pkt_len_median",
        "fwd_pkt_len_p95",
        "bwd_pkt_len_min",
        "bwd_pkt_len_max",
        "bwd_pkt_len_mean",
        "bwd_pkt_len_std",
        "bwd_pkt_len_median",
        "bwd_pkt_len_p95",
        # IAT
        "flow_iat_min",
        "flow_iat_max",
        "flow_iat_mean",
        "flow_iat_std",
        "flow_iat_var",
        "flow_iat_median",
        "flow_iat_p10",
        "flow_iat_p25",
        "flow_iat_p75",
        "flow_iat_p90",
        "flow_iat_p95",
        "flow_iat_p99",
        "flow_iat_iqr",
        "fwd_iat_min",
        "fwd_iat_max",
        "fwd_iat_mean",
        "fwd_iat_std",
        "bwd_iat_min",
        "bwd_iat_max",
        "bwd_iat_mean",
        "bwd_iat_std",
        # active/idle
        "active_min",
        "active_max",
        "active_mean",
        "active_std",
        "idle_min",
        "idle_max",
        "idle_mean",
        "idle_std",
        # IP header signals
        "ttl_min",
        "ttl_max",
        "ttl_mean",
        "ttl_std",
        "ip_len_min",
        "ip_len_max",
        "ip_len_mean",
        "ip_len_std",
        # TCP flags + behavior
        "fin_cnt",
        "syn_cnt",
        "rst_cnt",
        "psh_cnt",
        "ack_cnt",
        "urg_cnt",
        "ece_cnt",
        "cwr_cnt",
        "handshake_success",
        "syn_ack_rtt_ms",
        "retrans_cnt",
        "dup_ack_cnt",
        "ooo_cnt",
        "zero_window_cnt",
        "window_bytes_fwd_init",
        "window_bytes_bwd_init",
        # protocol/app markers
        "proto_is_tcp",
        "proto_is_udp",
        "proto_is_icmp",
        "proto_is_arp",
        "app_is_http",
        "app_is_https",
        "app_is_dns",
        "app_is_dhcp",
        "app_is_telnet",
        "app_is_ssh",
        "app_is_smtp",
        "app_is_irc",
        "app_is_ftp",
        "app_is_mqtt",
        "app_is_coap",
        # HTTP (request + response)
        "http_req_cnt",
        "http_method_get_ratio",
        "http_method_post_ratio",
        "http_uri_len_mean",
        "http_query_len_mean",
        "http_header_bytes_mean",
        "sqli_pattern_hit_ratio",
        "http_resp_cnt",
        "http_status_2xx",
        "http_status_3xx",
        "http_status_4xx",
        "http_status_5xx",
        "http_401_403_cnt",
        # DNS
        "dns_query_cnt",
        "dns_resp_cnt",
        "dns_unique_qname_cnt",
        "dns_nxdomain_cnt",
        "dns_qname_entropy_mean",
        # TLS (lightweight)
        "tls_record_cnt",
        "tls_handshake_cnt",
        "tls_clienthello_cnt",
        "tls_serverhello_cnt",
        "tls_appdata_bytes_fwd",
        "tls_appdata_bytes_bwd",
        # ARP
        "arp_pkt_cnt",
        "arp_reply_ratio",
        "ip_mac_change_cnt",
        "gratuitous_arp_cnt",
        # Context (1s/5s)
        "dst_1s_conn_cnt",
        "dst_1s_unique_src",
        "dst_1s_unique_srcport",
        "dst_1s_unique_dstport",
        "dst_1s_syn_cnt_total",
        "dst_1s_http_req_cnt",
        "dst_5s_conn_cnt",
        "dst_5s_unique_src",
        "dst_5s_unique_srcport",
        "dst_5s_unique_dstport",
        "dst_5s_syn_cnt_total",
        "dst_5s_http_req_cnt",
        "src_1s_conn_cnt",
        "src_1s_unique_dst",
        "src_1s_unique_dstport",
        "src_1s_rst_cnt_total",
        "src_1s_fail_handshake_ratio",
        "src_5s_conn_cnt",
        "src_5s_unique_dst",
        "src_5s_unique_dstport",
        "src_5s_rst_cnt_total",
        "src_5s_fail_handshake_ratio",
        # labels (filled by your merge step)
        "Label",
        "is_attack",
    ]

    def _window_features(self, win_packets: List[dict], pcap_file: str, window_index: int) -> Dict[str, object]:
        # timestamps
        ts_list = [p["ts"] for p in win_packets]
        ts_start = float(min(ts_list)) if ts_list else 0.0
        ts_end = float(max(ts_list)) if ts_list else 0.0
        flow_duration = float(ts_end - ts_start) if ts_end >= ts_start else 0.0

        # choose main 5-tuple by most common among IP packets
        tuples = []
        for p in win_packets:
            if p["is_ip"]:
                tuples.append((p["src_ip"], p["src_port"], p["dst_ip"], p["dst_port"], p["ip_proto"]))
        if tuples:
            (src_ip, src_port, dst_ip, dst_port, ip_proto), _ = Counter(tuples).most_common(1)[0]
        else:
            src_ip, src_port, dst_ip, dst_port, ip_proto = "", 0, "", 0, 0

        flow_id = f"{os.path.basename(pcap_file)}:w{window_index}:{src_ip}:{src_port}->{dst_ip}:{dst_port}:{ip_proto}"

        # direction: based on first IP packet's (src_ip, src_port)
        initiator = None
        for p in win_packets:
            if p["is_ip"]:
                initiator = (p["src_ip"], p["src_port"])
                break
        fwd = [p for p in win_packets if initiator and p["is_ip"] and (p["src_ip"], p["src_port"]) == initiator]
        bwd = [p for p in win_packets if initiator and p["is_ip"] and (p["src_ip"], p["src_port"]) != initiator]

        pkt_lens = [p["pkt_len"] for p in win_packets]
        tot_pkts = int(len(pkt_lens))
        tot_bytes = int(sum(pkt_lens))

        tot_fwd_pkts = int(len(fwd))
        tot_bwd_pkts = int(len(bwd))
        tot_fwd_bytes = int(sum([p["pkt_len"] for p in fwd]))
        tot_bwd_bytes = int(sum([p["pkt_len"] for p in bwd]))

        fwd_bwd_bytes_ratio = _safe_div(tot_fwd_bytes, tot_bwd_bytes)
        fwd_bwd_pkts_ratio = _safe_div(tot_fwd_pkts, tot_bwd_pkts)
        bytes_per_pkt = _safe_div(tot_bytes, tot_pkts)

        flow_pkts_per_sec = _safe_div(tot_pkts, flow_duration)
        flow_bytes_per_sec = _safe_div(tot_bytes, flow_duration)

        # pkt len stats
        arr = np.asarray(pkt_lens, dtype=float) if pkt_lens else np.asarray([], dtype=float)
        pkt_len_min = float(arr.min()) if arr.size else 0.0
        pkt_len_max = float(arr.max()) if arr.size else 0.0
        pkt_len_mean = float(arr.mean()) if arr.size else 0.0
        pkt_len_std = float(arr.std(ddof=0)) if arr.size else 0.0
        pkt_len_var = float(arr.var(ddof=0)) if arr.size else 0.0
        pkt_len_median = float(np.median(arr)) if arr.size else 0.0
        pkt_len_p10 = _pct(arr, 10)
        pkt_len_p25 = _pct(arr, 25)
        pkt_len_p75 = _pct(arr, 75)
        pkt_len_p90 = _pct(arr, 90)
        pkt_len_p95 = _pct(arr, 95)
        pkt_len_p99 = _pct(arr, 99)
        pkt_len_iqr = float(pkt_len_p75 - pkt_len_p25)

        def _dir_stats(pkts):
            a = np.asarray([p["pkt_len"] for p in pkts], dtype=float) if pkts else np.asarray([], dtype=float)
            if a.size == 0:
                return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return (
                float(a.min()),
                float(a.max()),
                float(a.mean()),
                float(a.std(ddof=0)),
                float(np.median(a)),
                float(np.percentile(a, 95)),
            )

        fwd_pkt_len_min, fwd_pkt_len_max, fwd_pkt_len_mean, fwd_pkt_len_std, fwd_pkt_len_median, fwd_pkt_len_p95 = _dir_stats(fwd)
        bwd_pkt_len_min, bwd_pkt_len_max, bwd_pkt_len_mean, bwd_pkt_len_std, bwd_pkt_len_median, bwd_pkt_len_p95 = _dir_stats(bwd)

        # IAT stats
        ts_sorted = sorted(ts_list)
        gaps = np.diff(ts_sorted) if len(ts_sorted) >= 2 else np.asarray([], dtype=float)
        flow_iat_min = float(gaps.min()) if gaps.size else 0.0
        flow_iat_max = float(gaps.max()) if gaps.size else 0.0
        flow_iat_mean = float(gaps.mean()) if gaps.size else 0.0
        flow_iat_std = float(gaps.std(ddof=0)) if gaps.size else 0.0
        flow_iat_var = float(gaps.var(ddof=0)) if gaps.size else 0.0
        flow_iat_median = float(np.median(gaps)) if gaps.size else 0.0
        flow_iat_p10 = _pct(gaps, 10)
        flow_iat_p25 = _pct(gaps, 25)
        flow_iat_p75 = _pct(gaps, 75)
        flow_iat_p90 = _pct(gaps, 90)
        flow_iat_p95 = _pct(gaps, 95)
        flow_iat_p99 = _pct(gaps, 99)
        flow_iat_iqr = float(flow_iat_p75 - flow_iat_p25)

        def _iat_dir(pkts):
            t = sorted([p["ts"] for p in pkts])
            g = np.diff(t) if len(t) >= 2 else np.asarray([], dtype=float)
            if g.size == 0:
                return (0.0, 0.0, 0.0, 0.0)
            return (float(g.min()), float(g.max()), float(g.mean()), float(g.std(ddof=0)))

        fwd_iat_min, fwd_iat_max, fwd_iat_mean, fwd_iat_std = _iat_dir(fwd)
        bwd_iat_min, bwd_iat_max, bwd_iat_mean, bwd_iat_std = _iat_dir(bwd)

        # active / idle
        idle_threshold = 2.0
        active_times = []
        idle_times = []
        if len(ts_sorted) >= 2:
            start = ts_sorted[0]
            prev = ts_sorted[0]
            for t in ts_sorted[1:]:
                gap = t - prev
                if gap > idle_threshold:
                    active_times.append(prev - start)
                    idle_times.append(gap)
                    start = t
                prev = t
            active_times.append(ts_sorted[-1] - start)

        def _minmaxmeanstd(x):
            if not x:
                return (0.0, 0.0, 0.0, 0.0)
            a = np.asarray(x, dtype=float)
            return (float(a.min()), float(a.max()), float(a.mean()), float(a.std(ddof=0)))

        active_min, active_max, active_mean, active_std = _minmaxmeanstd(active_times)
        idle_min, idle_max, idle_mean, idle_std = _minmaxmeanstd(idle_times)

        # TTL/IP length stats (IP only)
        ttl_arr = np.asarray([p.get("ttl", 0) for p in win_packets if p["is_ip"]], dtype=float)
        iplen_arr = np.asarray([p.get("ip_len", 0) for p in win_packets if p["is_ip"]], dtype=float)
        ttl_min = float(ttl_arr.min()) if ttl_arr.size else 0.0
        ttl_max = float(ttl_arr.max()) if ttl_arr.size else 0.0
        ttl_mean = float(ttl_arr.mean()) if ttl_arr.size else 0.0
        ttl_std = float(ttl_arr.std(ddof=0)) if ttl_arr.size else 0.0
        ip_len_min = float(iplen_arr.min()) if iplen_arr.size else 0.0
        ip_len_max = float(iplen_arr.max()) if iplen_arr.size else 0.0
        ip_len_mean = float(iplen_arr.mean()) if iplen_arr.size else 0.0
        ip_len_std = float(iplen_arr.std(ddof=0)) if iplen_arr.size else 0.0

        # flags + TCP-related
        fin_cnt = syn_cnt = rst_cnt = psh_cnt = ack_cnt = urg_cnt = ece_cnt = cwr_cnt = 0
        retrans_cnt = dup_ack_cnt = ooo_cnt = 0
        zero_window_cnt = 0
        window_bytes_fwd_init = 0
        window_bytes_bwd_init = 0

        proto_is_tcp = 0
        proto_is_udp = 0
        proto_is_icmp = 0
        proto_is_arp = 0

        app_is_http = 0
        app_is_https = 0
        app_is_dns = 0
        app_is_dhcp = 0
        app_is_telnet = 0
        app_is_ssh = 0
        app_is_smtp = 0
        app_is_irc = 0
        app_is_ftp = 0
        app_is_mqtt = 0
        app_is_coap = 0

        http_req_cnt = 0
        http_get_cnt = 0
        http_post_cnt = 0
        http_uri_lens = []
        http_query_lens = []
        http_header_bytes = []
        sqli_hits = 0

        http_resp_cnt = 0
        http_status_2xx = 0
        http_status_3xx = 0
        http_status_4xx = 0
        http_status_5xx = 0
        http_401_403_cnt = 0

        dns_query_cnt = 0
        dns_resp_cnt = 0
        dns_nxdomain_cnt = 0
        dns_qname_entropy = []
        dns_qnames = []

        tls_record_cnt = 0
        tls_handshake_cnt = 0
        tls_clienthello_cnt = 0
        tls_serverhello_cnt = 0
        tls_appdata_bytes_fwd = 0
        tls_appdata_bytes_bwd = 0

        arp_pkt_cnt = 0
        arp_reply_cnt = 0
        gratuitous_arp_cnt = 0
        ip_mac_map = {}  # ip -> set(mac)

        # retrans/dup-ack/ooo tracking
        tcp_seq_seen = {}
        tcp_ack_seen = {}
        tcp_max_seq = {}

        # handshake rtt
        syn_ts = None
        synack_ts = None
        handshake_success = 0
        syn_ack_rtt_ms = 0.0

        got_fwd_win = False
        got_bwd_win = False

        for p in win_packets:
            proto_is_tcp |= int(p["is_tcp"])
            proto_is_udp |= int(p["is_udp"])
            proto_is_icmp |= int(p["is_icmp"])
            proto_is_arp |= int(p["is_arp"])

            if p["is_arp"]:
                arp_pkt_cnt += 1
                arp_reply_cnt += int(p.get("arp_is_reply", 0))
                gratuitous_arp_cnt += int(p.get("arp_gratuitous", 0))
                spa = p.get("arp_spa", "")
                sha = p.get("arp_sha", "")
                if spa and sha:
                    ip_mac_map.setdefault(spa, set()).add(sha)
                continue

            if not p["is_ip"]:
                continue

            # app markers
            app_is_http |= int(p.get("app_http", 0))
            app_is_https |= int(p.get("app_https", 0))
            app_is_dns |= int(p.get("app_dns", 0))
            app_is_dhcp |= int(p.get("app_dhcp", 0))
            app_is_telnet |= int(p.get("app_telnet", 0))
            app_is_ssh |= int(p.get("app_ssh", 0))
            app_is_smtp |= int(p.get("app_smtp", 0))
            app_is_irc |= int(p.get("app_irc", 0))
            app_is_ftp |= int(p.get("app_ftp", 0))
            app_is_mqtt |= int(p.get("app_mqtt", 0))
            app_is_coap |= int(p.get("app_coap", 0))

            # DNS
            if int(p.get("app_dns", 0)) == 1:
                if int(p.get("dns_is_response", 0)) == 1:
                    dns_resp_cnt += 1
                    if int(p.get("dns_rcode", 0)) == 3:
                        dns_nxdomain_cnt += 1
                else:
                    dns_query_cnt += 1
                qn = p.get("dns_qname")
                if qn:
                    dns_qnames.append(qn)
                    dns_qname_entropy.append(_entropy_str(qn))

            # TCP
            if p["is_tcp"]:
                flags = int(p.get("tcp_flags", 0))
                if flags & dpkt.tcp.TH_FIN:
                    fin_cnt += 1
                if flags & dpkt.tcp.TH_SYN:
                    syn_cnt += 1
                if flags & dpkt.tcp.TH_RST:
                    rst_cnt += 1
                if flags & dpkt.tcp.TH_PUSH:
                    psh_cnt += 1
                if flags & dpkt.tcp.TH_ACK:
                    ack_cnt += 1
                if flags & dpkt.tcp.TH_URG:
                    urg_cnt += 1
                if flags & dpkt.tcp.TH_ECE:
                    ece_cnt += 1
                if flags & dpkt.tcp.TH_CWR:
                    cwr_cnt += 1

                # initial window sizes (fwd/bwd)
                if initiator and got_fwd_win is False and (p["src_ip"], p["src_port"]) == initiator:
                    window_bytes_fwd_init = int(p.get("tcp_win", 0))
                    got_fwd_win = True
                if initiator and got_bwd_win is False and (p["src_ip"], p["src_port"]) != initiator:
                    window_bytes_bwd_init = int(p.get("tcp_win", 0))
                    got_bwd_win = True

                # handshake tracking (SYN then SYN+ACK)
                if flags & dpkt.tcp.TH_SYN and not (flags & dpkt.tcp.TH_ACK):
                    if syn_ts is None:
                        syn_ts = float(p["ts"])
                if (flags & dpkt.tcp.TH_SYN) and (flags & dpkt.tcp.TH_ACK):
                    if syn_ts is not None and synack_ts is None:
                        synack_ts = float(p["ts"])
                        handshake_success = 1
                        syn_ack_rtt_ms = float((synack_ts - syn_ts) * 1000.0) if synack_ts >= syn_ts else 0.0

                # retrans/dup-ack/ooo
                key = (p["src_ip"], p["src_port"], p["dst_ip"], p["dst_port"])
                seq = int(p.get("tcp_seq", 0))
                ack = int(p.get("tcp_ack", 0))
                tcp_seq_seen.setdefault(key, set())
                tcp_ack_seen.setdefault(key, set())
                if seq in tcp_seq_seen[key]:
                    retrans_cnt += 1
                tcp_seq_seen[key].add(seq)
                if ack in tcp_ack_seen[key]:
                    dup_ack_cnt += 1
                tcp_ack_seen[key].add(ack)
                mx = tcp_max_seq.get(key)
                if mx is not None and seq < mx:
                    ooo_cnt += 1
                tcp_max_seq[key] = max(mx, seq) if mx is not None else seq

                if int(p.get("tcp_win", 0)) == 0:
                    zero_window_cnt += 1

                # TLS lightweight probe (only if https port)
                if int(p.get("app_https", 0)) == 1 and p.get("tcp_payload"):
                    ct, hs = _tls_probe(p["tcp_payload"])
                    if ct != 0:
                        tls_record_cnt += 1
                        if ct == 22:
                            tls_handshake_cnt += 1
                            if hs == 1:
                                tls_clienthello_cnt += 1
                            elif hs == 2:
                                tls_serverhello_cnt += 1
                        elif ct == 23:
                            # count appdata bytes by direction
                            if initiator and (p["src_ip"], p["src_port"]) == initiator:
                                tls_appdata_bytes_fwd += int(len(p["tcp_payload"]))
                            else:
                                tls_appdata_bytes_bwd += int(len(p["tcp_payload"]))

                # HTTP request / response parse
                if int(p.get("app_http", 0)) == 1 and p.get("tcp_payload"):
                    payload = p["tcp_payload"]
                    # request
                    if int(p.get("http_req", 0)) == 1:
                        http_req_cnt += 1
                        m = (p.get("http_method") or "").upper()
                        if m == "GET":
                            http_get_cnt += 1
                        elif m == "POST":
                            http_post_cnt += 1
                        uri = p.get("http_uri")
                        if uri:
                            http_uri_lens.append(len(uri))
                            if "?" in uri:
                                http_query_lens.append(len(uri.split("?", 1)[1]))
                        hb = p.get("http_header_bytes")
                        if hb is not None:
                            http_header_bytes.append(int(hb))
                        # sqli patterns
                        u = (uri or "").lower()
                        for pat in _SQLI_PATTERNS:
                            if pat in u:
                                sqli_hits += 1
                                break
                    # response (best-effort)
                    if payload.startswith(b"HTTP/"):
                        try:
                            resp = dpkt.http.Response(payload)
                            st = int(resp.status) if hasattr(resp, "status") and resp.status is not None else 0
                        except Exception:
                            # fallback: HTTP/1.1 404 ...
                            st = 0
                            try:
                                first = payload.split(b"\r\n", 1)[0].decode("latin-1", errors="ignore")
                                parts = first.split()
                                if len(parts) >= 2 and parts[1].isdigit():
                                    st = int(parts[1])
                            except Exception:
                                pass
                        if st > 0:
                            http_resp_cnt += 1
                            if 200 <= st <= 299:
                                http_status_2xx += 1
                            elif 300 <= st <= 399:
                                http_status_3xx += 1
                            elif 400 <= st <= 499:
                                http_status_4xx += 1
                            elif 500 <= st <= 599:
                                http_status_5xx += 1
                            if st in (401, 403):
                                http_401_403_cnt += 1

        # ARP ip->mac changes
        ip_mac_change_cnt = sum(1 for _, s in ip_mac_map.items() if len(s) > 1)
        arp_reply_ratio = _safe_div(arp_reply_cnt, arp_pkt_cnt)

        http_method_get_ratio = _safe_div(http_get_cnt, http_req_cnt)
        http_method_post_ratio = _safe_div(http_post_cnt, http_req_cnt)
        http_uri_len_mean = float(np.mean(http_uri_lens)) if http_uri_lens else 0.0
        http_query_len_mean = float(np.mean(http_query_lens)) if http_query_lens else 0.0
        http_header_bytes_mean = float(np.mean(http_header_bytes)) if http_header_bytes else 0.0
        sqli_pattern_hit_ratio = _safe_div(sqli_hits, http_req_cnt)

        dns_unique_qname_cnt = float(len(set(dns_qnames))) if dns_qnames else 0.0
        dns_qname_entropy_mean = float(np.mean(dns_qname_entropy)) if dns_qname_entropy else 0.0

        # update context + compute context features (includes this window)
        self.ctx.update(
            now=ts_end,
            src_ip=src_ip,
            src_port=int(src_port),
            dst_ip=dst_ip,
            dst_port=int(dst_port),
            syn_cnt=int(syn_cnt),
            rst_cnt=int(rst_cnt),
            http_req_cnt=int(http_req_cnt),
            tcp_handshake_success=int(handshake_success),
            proto_is_tcp=int(proto_is_tcp),
        )
        ctx_feats = self.ctx.features(now=ts_end, src_ip=src_ip, dst_ip=dst_ip)

        row = {
            "flow_id": flow_id,
            "ts_start": float(ts_start),
            "ts_end": float(ts_end),
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_ip_hash": int(_crc32_u32(src_ip)),
            "dst_ip_hash": int(_crc32_u32(dst_ip)),
            "src_port": int(src_port),
            "dst_port": int(dst_port),
            "ip_proto": int(ip_proto),
            "pcap_file": pcap_file,
            "flow_duration": float(flow_duration),
            "tot_pkts": int(tot_pkts),
            "tot_bytes": int(tot_bytes),
            "tot_fwd_pkts": int(tot_fwd_pkts),
            "tot_bwd_pkts": int(tot_bwd_pkts),
            "tot_fwd_bytes": int(tot_fwd_bytes),
            "tot_bwd_bytes": int(tot_bwd_bytes),
            "fwd_bwd_bytes_ratio": float(fwd_bwd_bytes_ratio),
            "fwd_bwd_pkts_ratio": float(fwd_bwd_pkts_ratio),
            "bytes_per_pkt": float(bytes_per_pkt),
            "flow_pkts_per_sec": float(flow_pkts_per_sec),
            "flow_bytes_per_sec": float(flow_bytes_per_sec),
            "pkt_len_min": float(pkt_len_min),
            "pkt_len_max": float(pkt_len_max),
            "pkt_len_mean": float(pkt_len_mean),
            "pkt_len_std": float(pkt_len_std),
            "pkt_len_var": float(pkt_len_var),
            "pkt_len_median": float(pkt_len_median),
            "pkt_len_p10": float(pkt_len_p10),
            "pkt_len_p25": float(pkt_len_p25),
            "pkt_len_p75": float(pkt_len_p75),
            "pkt_len_p90": float(pkt_len_p90),
            "pkt_len_p95": float(pkt_len_p95),
            "pkt_len_p99": float(pkt_len_p99),
            "pkt_len_iqr": float(pkt_len_iqr),
            "fwd_pkt_len_min": float(fwd_pkt_len_min),
            "fwd_pkt_len_max": float(fwd_pkt_len_max),
            "fwd_pkt_len_mean": float(fwd_pkt_len_mean),
            "fwd_pkt_len_std": float(fwd_pkt_len_std),
            "fwd_pkt_len_median": float(fwd_pkt_len_median),
            "fwd_pkt_len_p95": float(fwd_pkt_len_p95),
            "bwd_pkt_len_min": float(bwd_pkt_len_min),
            "bwd_pkt_len_max": float(bwd_pkt_len_max),
            "bwd_pkt_len_mean": float(bwd_pkt_len_mean),
            "bwd_pkt_len_std": float(bwd_pkt_len_std),
            "bwd_pkt_len_median": float(bwd_pkt_len_median),
            "bwd_pkt_len_p95": float(bwd_pkt_len_p95),
            "flow_iat_min": float(flow_iat_min),
            "flow_iat_max": float(flow_iat_max),
            "flow_iat_mean": float(flow_iat_mean),
            "flow_iat_std": float(flow_iat_std),
            "flow_iat_var": float(flow_iat_var),
            "flow_iat_median": float(flow_iat_median),
            "flow_iat_p10": float(flow_iat_p10),
            "flow_iat_p25": float(flow_iat_p25),
            "flow_iat_p75": float(flow_iat_p75),
            "flow_iat_p90": float(flow_iat_p90),
            "flow_iat_p95": float(flow_iat_p95),
            "flow_iat_p99": float(flow_iat_p99),
            "flow_iat_iqr": float(flow_iat_iqr),
            "fwd_iat_min": float(fwd_iat_min),
            "fwd_iat_max": float(fwd_iat_max),
            "fwd_iat_mean": float(fwd_iat_mean),
            "fwd_iat_std": float(fwd_iat_std),
            "bwd_iat_min": float(bwd_iat_min),
            "bwd_iat_max": float(bwd_iat_max),
            "bwd_iat_mean": float(bwd_iat_mean),
            "bwd_iat_std": float(bwd_iat_std),
            "active_min": float(active_min),
            "active_max": float(active_max),
            "active_mean": float(active_mean),
            "active_std": float(active_std),
            "idle_min": float(idle_min),
            "idle_max": float(idle_max),
            "idle_mean": float(idle_mean),
            "idle_std": float(idle_std),
            "ttl_min": float(ttl_min),
            "ttl_max": float(ttl_max),
            "ttl_mean": float(ttl_mean),
            "ttl_std": float(ttl_std),
            "ip_len_min": float(ip_len_min),
            "ip_len_max": float(ip_len_max),
            "ip_len_mean": float(ip_len_mean),
            "ip_len_std": float(ip_len_std),
            "fin_cnt": int(fin_cnt),
            "syn_cnt": int(syn_cnt),
            "rst_cnt": int(rst_cnt),
            "psh_cnt": int(psh_cnt),
            "ack_cnt": int(ack_cnt),
            "urg_cnt": int(urg_cnt),
            "ece_cnt": int(ece_cnt),
            "cwr_cnt": int(cwr_cnt),
            "handshake_success": int(handshake_success),
            "syn_ack_rtt_ms": float(syn_ack_rtt_ms),
            "retrans_cnt": int(retrans_cnt),
            "dup_ack_cnt": int(dup_ack_cnt),
            "ooo_cnt": int(ooo_cnt),
            "zero_window_cnt": int(zero_window_cnt),
            "window_bytes_fwd_init": int(window_bytes_fwd_init),
            "window_bytes_bwd_init": int(window_bytes_bwd_init),
            "proto_is_tcp": int(proto_is_tcp),
            "proto_is_udp": int(proto_is_udp),
            "proto_is_icmp": int(proto_is_icmp),
            "proto_is_arp": int(proto_is_arp),
            "app_is_http": int(app_is_http),
            "app_is_https": int(app_is_https),
            "app_is_dns": int(app_is_dns),
            "app_is_dhcp": int(app_is_dhcp),
            "app_is_telnet": int(app_is_telnet),
            "app_is_ssh": int(app_is_ssh),
            "app_is_smtp": int(app_is_smtp),
            "app_is_irc": int(app_is_irc),
            "app_is_ftp": int(app_is_ftp),
            "app_is_mqtt": int(app_is_mqtt),
            "app_is_coap": int(app_is_coap),
            "http_req_cnt": int(http_req_cnt),
            "http_method_get_ratio": float(http_method_get_ratio),
            "http_method_post_ratio": float(http_method_post_ratio),
            "http_uri_len_mean": float(http_uri_len_mean),
            "http_query_len_mean": float(http_query_len_mean),
            "http_header_bytes_mean": float(http_header_bytes_mean),
            "sqli_pattern_hit_ratio": float(sqli_pattern_hit_ratio),
            "http_resp_cnt": int(http_resp_cnt),
            "http_status_2xx": int(http_status_2xx),
            "http_status_3xx": int(http_status_3xx),
            "http_status_4xx": int(http_status_4xx),
            "http_status_5xx": int(http_status_5xx),
            "http_401_403_cnt": int(http_401_403_cnt),
            "dns_query_cnt": int(dns_query_cnt),
            "dns_resp_cnt": int(dns_resp_cnt),
            "dns_unique_qname_cnt": float(dns_unique_qname_cnt),
            "dns_nxdomain_cnt": int(dns_nxdomain_cnt),
            "dns_qname_entropy_mean": float(dns_qname_entropy_mean),
            "tls_record_cnt": int(tls_record_cnt),
            "tls_handshake_cnt": int(tls_handshake_cnt),
            "tls_clienthello_cnt": int(tls_clienthello_cnt),
            "tls_serverhello_cnt": int(tls_serverhello_cnt),
            "tls_appdata_bytes_fwd": int(tls_appdata_bytes_fwd),
            "tls_appdata_bytes_bwd": int(tls_appdata_bytes_bwd),
            "arp_pkt_cnt": int(arp_pkt_cnt),
            "arp_reply_ratio": float(arp_reply_ratio),
            "ip_mac_change_cnt": int(ip_mac_change_cnt),
            "gratuitous_arp_cnt": int(gratuitous_arp_cnt),
            # context features
            **{k: float(v) for k, v in ctx_feats.items()},
            # filled later
            "Label": "",
            "is_attack": 0,
        }

        # ensure all schema columns exist
        for c in self.COLUMNS:
            if c not in row:
                row[c] = 0
        return row

    def pcap_evaluation(self, pcap_file: str, csv_file_name: str) -> bool:
        rows = []
        win = []
        window_index = 0

        try:
            with open(pcap_file, "rb") as f:
                reader = dpkt.pcap.Reader(f)

                for ts, buf in reader:
                    pkt_len = len(buf)
                    record = {
                        "ts": float(ts),
                        "pkt_len": int(pkt_len),
                        "is_ip": False,
                        "is_tcp": False,
                        "is_udp": False,
                        "is_icmp": False,
                        "is_arp": False,
                        "src_ip": "",
                        "dst_ip": "",
                        "src_port": 0,
                        "dst_port": 0,
                        "ip_proto": 0,
                        "ttl": 0,
                        "ip_len": 0,
                        "tcp_flags": 0,
                        "tcp_seq": 0,
                        "tcp_ack": 0,
                        "tcp_win": 0,
                        "tcp_payload": b"",
                        "app_http": 0,
                        "app_https": 0,
                        "app_dns": 0,
                        "app_dhcp": 0,
                        "app_telnet": 0,
                        "app_ssh": 0,
                        "app_smtp": 0,
                        "app_irc": 0,
                        "app_ftp": 0,
                        "app_mqtt": 0,
                        "app_coap": 0,
                        "http_req": 0,
                        "http_method": "",
                        "http_uri": None,
                        "http_header_bytes": None,
                        "dns_qname": None,
                        "dns_is_response": 0,
                        "dns_rcode": 0,
                        "arp_is_reply": 0,
                        "arp_gratuitous": 0,
                        "arp_spa": "",
                        "arp_sha": "",
                    }

                    try:
                        eth = dpkt.ethernet.Ethernet(buf)

                        # ARP
                        if isinstance(eth.data, dpkt.arp.ARP):
                            a = eth.data
                            record["is_arp"] = True
                            record["arp_spa"] = _ip_to_str(a.spa) if a.spa else ""
                            record["arp_sha"] = a.sha.hex() if a.sha else ""
                            record["arp_is_reply"] = 1 if a.op == dpkt.arp.ARP_OP_REPLY else 0
                            if a.spa and a.tpa and a.spa == a.tpa:
                                record["arp_gratuitous"] = 1
                            win.append(record)

                        # IPv4 only
                        elif isinstance(eth.data, dpkt.ip.IP):
                            ip = eth.data
                            record["is_ip"] = True
                            record["src_ip"] = _ip_to_str(ip.src)
                            record["dst_ip"] = _ip_to_str(ip.dst)
                            record["ip_proto"] = int(ip.p)
                            record["ttl"] = int(getattr(ip, "ttl", 0) or 0)
                            record["ip_len"] = int(getattr(ip, "len", 0) or 0)

                            # ICMP
                            if ip.p == dpkt.ip.IP_PROTO_ICMP:
                                record["is_icmp"] = True

                            # TCP
                            if isinstance(ip.data, dpkt.tcp.TCP):
                                tcp = ip.data
                                record["is_tcp"] = True
                                record["src_port"] = int(tcp.sport)
                                record["dst_port"] = int(tcp.dport)
                                record["tcp_flags"] = int(tcp.flags)
                                record["tcp_seq"] = int(tcp.seq)
                                record["tcp_ack"] = int(tcp.ack)
                                record["tcp_win"] = int(tcp.win)
                                payload = bytes(tcp.data) if tcp.data else b""
                                record["tcp_payload"] = payload

                                record["app_http"] = 1 if _is_http_port(tcp.sport, tcp.dport) else 0
                                record["app_https"] = 1 if _is_https_port(tcp.sport, tcp.dport) else 0

                                record["app_telnet"] = 1 if _is_telnet_port(tcp.sport, tcp.dport) else 0
                                record["app_ssh"] = 1 if _is_ssh_port(tcp.sport, tcp.dport) else 0
                                record["app_smtp"] = 1 if _is_smtp_port(tcp.sport, tcp.dport) else 0
                                record["app_irc"] = 1 if _is_irc_port(tcp.sport, tcp.dport) else 0
                                record["app_ftp"] = 1 if _is_ftp_port(tcp.sport, tcp.dport) else 0
                                record["app_mqtt"] = 1 if _is_mqtt_port(tcp.sport, tcp.dport) else 0

                                # HTTP request parse (best-effort)
                                if record["app_http"] == 1 and payload:
                                    try:
                                        req = dpkt.http.Request(payload)
                                        record["http_req"] = 1
                                        record["http_method"] = req.method.upper() if req.method else ""
                                        record["http_uri"] = req.uri if hasattr(req, "uri") else None
                                        record["http_header_bytes"] = (
                                            len(payload.split(b"\r\n\r\n", 1)[0])
                                            if b"\r\n\r\n" in payload
                                            else len(payload)
                                        )
                                    except Exception:
                                        # fallback heuristic
                                        first = payload.split(b"\r\n", 1)[0]
                                        if first.startswith((b"GET ", b"POST ", b"PUT ", b"DELETE ")):
                                            record["http_req"] = 1
                                            parts = first.decode("latin-1", errors="ignore").split()
                                            if len(parts) >= 2:
                                                record["http_method"] = parts[0].upper()
                                                record["http_uri"] = parts[1]
                                            record["http_header_bytes"] = (
                                                len(payload.split(b"\r\n\r\n", 1)[0])
                                                if b"\r\n\r\n" in payload
                                                else len(payload)
                                            )

                            # UDP
                            elif isinstance(ip.data, dpkt.udp.UDP):
                                udp = ip.data
                                record["is_udp"] = True
                                record["src_port"] = int(udp.sport)
                                record["dst_port"] = int(udp.dport)
                                record["app_dns"] = 1 if _is_dns_port(udp.sport, udp.dport) else 0
                                record["app_dhcp"] = 1 if _is_dhcp_port(udp.sport, udp.dport) else 0
                                record["app_coap"] = 1 if _is_coap_port(udp.sport, udp.dport) else 0
                                record["app_coap"] = 1 if _is_coap_port(udp.sport, udp.dport) else 0
                                record["app_smtp"] = 1 if _is_smtp_port(udp.sport, udp.dport) else 0

                                # DNS parse (best-effort)
                                if record["app_dns"] == 1 and udp.data:
                                    try:
                                        dns = dpkt.dns.DNS(udp.data)
                                        record["dns_is_response"] = int(getattr(dns, "qr", 0) or 0)
                                        record["dns_rcode"] = int(getattr(dns, "rcode", 0) or 0)
                                        if dns.qd and len(dns.qd) > 0 and dns.qd[0].name:
                                            record["dns_qname"] = dns.qd[0].name
                                    except Exception:
                                        pass

                            win.append(record)

                        else:
                            # other L2 types -> ignore
                            pass

                    except Exception:
                        # parse error -> ignore packet
                        continue

                    # if window full: compute row
                    if len(win) >= self.WINDOW_SIZE:
                        rows.append(self._window_features(win, pcap_file, window_index))
                        window_index += 1
                        win = []

                # flush remainder
                if len(win) > 0:
                    rows.append(self._window_features(win, pcap_file, window_index))

        except (dpkt.dpkt.NeedData, ValueError, OSError):
            pd.DataFrame(columns=self.COLUMNS).to_csv(csv_file_name + ".csv", index=False)
            return False

        df = pd.DataFrame(rows)
        for c in self.COLUMNS:
            if c not in df.columns:
                df[c] = 0
        df = df[self.COLUMNS]
        df.to_csv(csv_file_name + ".csv", index=False)
        return True
