#!/usr/bin/env python3
"""env_table.py: one row per window of a KV-injection run, the columns the MORI-IO guide's tables use.

  python3 tools/env_table.py results/e2e/<run> --experiment yutongwu-<run> --target n08-29 [--mb 1024]

Per window (tools/epio_summary.py's stretches: IO on to IO off): the decode step against the gap before, dispatch
against base (profiler capture), each KV transfer's time p50 / p99 and the per-NIC rate at the p50 (--mb MiB per NIC
per transfer), retransmitted packets / s and ACK timeouts / s on every node, ECN-marked packets / s received by the
target, CNPs / s received by every other node, and the window's MoRI IO environment (e2e/windows.sh <name>_mori_env).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from epio_summary import export, get, netmon_rate, step_med, windows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--vm", default="http://127.0.0.1:28528")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--mb", type=float, default=1024)
    a = ap.parse_args()
    vm, E = a.vm.rstrip("/"), f'experiment="{a.experiment}"'
    env = {}
    for line in open(os.path.join(a.run_dir, "events.tsv")):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3 and p[1].endswith("_mori_env"):
            env[p[1][: -len("_mori_env")]] = p[2]
    ep = {}
    for x in get(vm, "/api/v1/query", query=f'last_over_time(epio_ep_us{{{E},stat="mean"}}[30d])')["data"]["result"]:
        ep[(x["metric"]["window"], x["metric"]["kernel"])] = float(x["value"][1])
    base_disp = ep.get(("base", "dispatch"), float("nan"))
    print("| window | step vs gap | dispatch vs base | KV p50 / p99 ms | GB/s per NIC at p50 | retx pkts/s | "
          "ACK timeouts/s | ECN/s at target | CNP/s elsewhere | MoRI IO env |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    prev_end = None
    for w in windows(a.run_dir):
        A, B = w["a"], w["b"]
        st = step_med(vm, E, A, B)
        lb = step_med(vm, E, prev_end + 15, w["t0"]) if prev_end and w["t0"] - prev_end > 30 else float("nan")
        prev_end = w["t1"]
        kv = export(vm, f'epio_kv_ms{{{E},window="{w["name"]}",kind="transfer"}}', A, B + 30)
        tr = np.concatenate([x["values"] for x in kv] or [np.zeros(0)])
        p50 = float(np.percentile(tr, 50)) if tr.size else float("nan")
        p99 = float(np.percentile(tr, 99)) if tr.size else float("nan")
        disp = ep.get((w["name"], "dispatch"), float("nan"))
        f = lambda v, fmt="{:.1f}": "-" if v != v else fmt.format(v)  # noqa: E731
        print(f"| {w['name']} | {f((st / lb - 1) * 100 if lb == lb else float('nan'), '{:+.1f}%')} | "
              f"{f((disp / base_disp - 1) * 100, '{:+.0f}%')} | {f(p50)} / {f(p99)} | "
              f"{f(a.mb * 1.048576 / p50 if p50 == p50 else float('nan'))} | "
              f"{f(netmon_rate(vm, E, 'tx_rdma_retx_pkts', '.*', A, B), '{:,.0f}')} | "
              f"{f(netmon_rate(vm, E, 'tx_rdma_ack_timeout', '.*', A, B), '{:.1f}')} | "
              f"{f(netmon_rate(vm, E, 'rx_rdma_ecn_pkts', a.target, A, B), '{:,.0f}')} | "
              f"{f(netmon_rate(vm, E, 'rx_rdma_cnp_pkts', '.*', A, B) - netmon_rate(vm, E, 'rx_rdma_cnp_pkts', a.target, A, B), '{:,.0f}')} | "
              f"{env.get(w['name'], '')} |")


if __name__ == "__main__":
    main()
