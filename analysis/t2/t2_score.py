#!/usr/bin/env python3
"""T2 scorer (docs/prereg/T2_2026-11-28.md). One batch = one node. Usage: t2_score.py BATCH_DIR | --selftest

Conjecture: the stream's numbers do not depend on where its stop flag lives (host-mapped vs device memory).
Per-process quantities exactly as RW (analysis/rw/rw_score.py): s2, smem (l.48-53), gbps, solo_ms, arr (l.54-63);
share = Bnb_s / (Bp_s + Bnb_s) with Bp from the probe-alone cell and Bp_s = Bp / (1 + s2(probe+stream)) (decide l.121-124).
Bootstrap over processes (independent resampling per cell, B=2000, seed 20261128).
  d_share = share(dev) - share(host)                   REFUTED if |d| > 0.02 and its 95% CI excludes 0
  r_smem  = smem(P1+stream dev) / smem(host) - 1       REFUTED if |r| > 0.20 and its 95% CI excludes 0
POS (else VOID): the host-flag share and smem point estimates each lie inside RW's own 95% interval (RW_REF below).
NEG (else VOID): mapped_stop_reads == 0 in every device-flag process and > 0 in every host-flag process.
Note: D1's 67% share comes from rw_p_gu (no stream in that cell); it is unaffected by construction.
"""
import csv, json, math, os, random, statistics as st, sys

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, "..", "rw"), os.path.join(_here, "..", "pairs4")):
    if os.path.isfile(os.path.join(_p, "rw_score.py")) or os.path.isfile(os.path.join(_p, "pairs4_score.py")):
        if _p not in sys.path: sys.path.insert(0, _p)
import rw_score as RW   # noqa: E402

B_BOOT, SEED = 2000, 20261128
CELLS = {"p_ctl": "T2_p_ctl", "p_host": "T2_p_str_host", "p_dev": "T2_p_str_dev",
         "g_ctl": "T2_g_ctl", "g_host": "T2_g_str_host", "g_dev": "T2_g_str_dev"}
# RW 95% intervals, computed 2026-11-28 BEFORE any T2 run with this file's share()/smem()/boot() on the RW batches
# (m1_545391b_gpu01/runs/pilot_gpu01_g2_20261112_1723, m1_545391b_gpu02/runs/pilot_gpu02_g0_20261112_1738; n=6 per cell):
# gpu01 share 0.3758 [0.3751, 0.3764], smem 0.0647 [0.0644, 0.0650]; gpu02 share 0.3754 [0.3745, 0.3764], smem 0.0647 [0.0642, 0.0654].
RW_REF = {"gpu01": ((0.3751, 0.3764), (0.0644, 0.0650)), "gpu02": ((0.3745, 0.3764), (0.0642, 0.0654))}
POOL = ("CLEAN", "TENANT_IDLE")


def proc(d):
    p = RW.P4.read_proc(d)
    rows = list(csv.DictReader(open(os.path.join(d, "results.csv"))))
    summ = [x for x in rows if x.get("phase") == "summary"]
    k = RW.P4.fnum(summ[-1].get("clock_ratio_A")) if summ else None
    p["smem"] = p["s1"] + 1 - 1 / k if RW.fin(p.get("s1")) and RW.fin(k) and k else None
    p["gbps"] = RW.mean([RW.P4.fnum(x.get("be_gbps")) for x in rows if x.get("phase") == "co"])
    p["reads"] = [RW.P4.fnum(x.get("mapped_stop_reads")) for x in rows if x.get("phase") == "co"]
    lp, sm = os.path.join(d, "launches.csv"), []
    if os.path.isfile(lp):
        sb = {x.get("block") for x in rows if x.get("phase") == "solo"}
        sm = [RW.P4.fnum(x.get("hp_ms")) for x in csv.DictReader(open(lp)) if x.get("phase") == "solo" and x.get("block") in sb]
    p["solo_ms"] = RW.mean(sm)
    try:
        meta = json.load(open(os.path.join(d, "meta.json"))); hp = meta.get("hp") if isinstance(meta.get("hp"), dict) else {}
    except (OSError, ValueError):
        hp = {}
    p["arr"] = RW.P4.fnum(hp.get("bytes_per_array"))
    return p


def share(ctl, stv):
    bp = RW.mean([2 * p["arr"] / (p["solo_ms"] * 1e-3) for p in ctl if RW.fin(p["arr"]) and RW.fin(p["solo_ms"]) and p["solo_ms"] > 0])
    s2 = RW.mean([p["s2"] for p in stv if RW.fin(p.get("s2"))])
    nb = RW.mean([p["gbps"] for p in stv if RW.fin(p.get("gbps"))])
    if None in (bp, s2, nb): return None
    bps = bp / (1 + s2)
    return nb * 1e9 / (bps + nb * 1e9)


def smem(v):
    return RW.mean([p["smem"] for p in v if RW.fin(p.get("smem"))])


def boot(fn, groups):
    rng = random.Random(SEED)
    out = []
    for _ in range(B_BOOT):
        r = fn(*[[rng.choice(g) for _ in g] for g in groups])
        if r is not None and math.isfinite(r): out.append(r)
    out.sort()
    if len(out) < 100: return float("nan"), float("nan")
    return out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]


def score(batch, emit=print, node=None):
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    by = {k: [] for k in CELLS}
    inv = {v: k for k, v in CELLS.items()}
    excl = 0
    for r in idx:
        if r.get("cell") not in inv or r.get("status") != "OK": continue
        if r.get("label") not in POOL: excl += 1; continue
        d = os.path.join(batch, r["subdir"])
        if os.path.isfile(os.path.join(d, "results.csv")): by[inv[r["cell"]]].append(proc(d))
    node = node or ("gpu01" if "gpu01" in batch else "gpu02" if "gpu02" in batch else "?")
    emit(f"T2 score batch={os.path.basename(os.path.normpath(batch))} node={node} excluded={excl} B={B_BOOT} seed={SEED}")
    for k, c in CELLS.items(): emit(f"N {c} processes={len(by[k])}")
    if any(len(by[k]) < 2 for k in CELLS):
        emit("VERDICT VOID (cells with < 2 processes)"); return "VOID (N)"
    void = []
    # NEG: read counter
    dev_bad = sum(1 for k in ("p_dev", "g_dev") for p in by[k] if not p["reads"] or any(x != 0 for x in p["reads"]))
    host_bad = sum(1 for k in ("p_host", "g_host") for p in by[k] if not p["reads"] or not all((x or 0) > 0 for x in p["reads"]))
    emit(f"NEG mapped_stop_reads: device processes with reads != 0: {dev_bad}; host processes without reads > 0: {host_bad}")
    if dev_bad or host_bad: void.append("NEG")
    # POS
    ref = RW_REF.get(node)
    sh_h = share(by["p_ctl"], by["p_host"]); shl, shu = boot(share, [by["p_ctl"], by["p_host"]])
    sm_h = smem(by["g_host"]); sml, smu = boot(smem, [by["g_host"]])
    if sh_h is None or sm_h is None:
        emit("VERDICT VOID (POS undefined)"); return "VOID (POS)"
    emit(f"POS host share={sh_h:.4f} [{shl:.4f}, {shu:.4f}] RW={ref[0] if ref else None}; "
         f"host smem={sm_h:.4f} [{sml:.4f}, {smu:.4f}] RW={ref[1] if ref else None}")
    if not ref or not (ref[0][0] <= sh_h <= ref[0][1] and ref[1][0] <= sm_h <= ref[1][1]): void.append("POS")
    # test quantities
    dfn = lambda c, h, d: (None if share(c, d) is None or share(c, h) is None else share(c, d) - share(c, h))
    d = dfn(by["p_ctl"], by["p_host"], by["p_dev"]); dl, du = boot(dfn, [by["p_ctl"], by["p_host"], by["p_dev"]])
    rfn = lambda h, dv: (None if not smem(h) else smem(dv) / smem(h) - 1)
    r = rfn(by["g_host"], by["g_dev"]); rl, ru = boot(rfn, [by["g_host"], by["g_dev"]])
    emit(f"T2 d_share(dev-host)={d:+.4f} [{dl:+.4f}, {du:+.4f}] limit 0.02; r_smem(dev/host-1)={r:+.4f} [{rl:+.4f}, {ru:+.4f}] limit 0.20")
    ref_s = abs(d) > 0.02 and (dl > 0 or du < 0)
    ref_m = abs(r) > 0.20 and (rl > 0 or ru < 0)
    if void: v = "VOID (" + ",".join(void) + ")"
    elif ref_s or ref_m: v = "REFUTED (" + ",".join(x for x, f in (("share", ref_s), ("smem", ref_m)) if f) + ")"
    else: v = "NOT_REFUTED" + (" [EQUIVALENT]" if -0.02 <= dl and du <= 0.02 and -0.20 <= rl and ru <= 0.20 else "")   # bounds above MDE: can confirm
    emit(f"VERDICT {v} batch {os.path.basename(os.path.normpath(batch))}")
    return v


def selftest():
    import tempfile
    hdr = "cell,cycle,subdir,exit_code,label,duration_s,gpu_uuid,status,attempt,flags,pid,proc_starttime,gpu_index"
    probe_arr, bp_solo = 64 * 2 ** 20, None

    def make(dev_share_shift=0.0, dev_smem_mult=1.0, host_share=0.3752, host_smem=0.0647, dev_reads=0, host_reads=50):
        tmp = tempfile.mkdtemp(prefix="t2st_")
        rows, k, rng = [], 0, random.Random(3)
        solo_ms = 2 * probe_arr / 2.6e12 * 1e3   # probe alone at 2.6 TB/s
        for key, c in CELLS.items():
            for j in range(6):
                k += 1; sub = f"p{k}"; os.makedirs(os.path.join(tmp, sub))
                dev = key.endswith("dev")
                sh = host_share + (dev_share_shift if dev else 0.0)
                e = 1 + rng.gauss(0, 0.003)
                if key.startswith("p_"):
                    if key == "p_ctl": s, gb = 0.0, None
                    else:   # choose s2 and be GB/s that give share sh at T = 3.19 TB/s
                        T = 3.19e12; nb = sh * T; bps = T - nb; s = (2.6e12 / bps) - 1; gb = nb / 1e9
                    kappa = 1.0
                else:
                    sm = host_smem * (dev_smem_mult if dev else 1.0)
                    s, gb, kappa = (0.0, None, 1.0) if key == "g_ctl" else (sm, 1475.0, 1.0)
                solo = solo_ms if key.startswith("p_") else 0.17
                with open(os.path.join(tmp, sub, "results.csv"), "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["block", "phase", "hp_ms_median", "be_gbps", "mapped_stop_reads", "slowdown", "slowdown_clockcorr", "clock_ratio_A", "sm_cyc_per_ns", "n_launch", "t_hp_start_ns", "t_hp_stop_ns"])
                    t0 = 1_000_000_000
                    for b in range(16):
                        co = b & 1
                        ms = solo * (1 + s * e if co else 1)
                        t0 += 10_000_000
                        w.writerow([b, "co" if co else "solo", f"{ms:.6f}",
                                    f"{gb * e:.3f}" if (co and gb) else "", (dev_reads if dev else host_reads) if (co and key not in ("p_ctl", "g_ctl")) else "",
                                    "", "", "", "1.98", 20, t0, t0 + int(ms * 1e6 * 20)])
                    w.writerow(["", "summary", "", "", "", f"{s * e:.6f}", f"{s * e:.6f}", f"{kappa:.4f}", "", "", "", ""])
                with open(os.path.join(tmp, sub, "launches.csv"), "w", newline="") as fh:
                    w = csv.writer(fh); w.writerow(["block", "phase", "launch", "hp_ms"])
                    for b in range(16): w.writerow([b, "co" if b & 1 else "solo", 0, f"{solo * (1 + s * e if b & 1 else 1):.6f}"])
                json.dump({"hp": {"bytes_per_array": probe_arr}}, open(os.path.join(tmp, sub, "meta.json"), "w"))
                rows.append(f"{c},1,{sub},0,TENANT_IDLE,1,GPU-x,OK,1,,{k},{k},0")
        open(os.path.join(tmp, "index.csv"), "w").write(hdr + "\n" + "\n".join(rows) + "\n")
        return tmp

    q = lambda s: None
    cases = [("not refuted", make(), "NOT_REFUTED [EQUIVALENT]"),
             ("PLANTED share shifts +5 points", make(dev_share_shift=0.05), "REFUTED (share)"),
             ("PLANTED smem x1.5", make(dev_smem_mult=1.5), "REFUTED (smem)"),
             ("PLANTED host share off RW (0.30)", make(host_share=0.30), "VOID (POS)"),
             ("PLANTED device cell reads mapped flag", make(dev_reads=3), "VOID (NEG)"),
             ("PLANTED host counter dead", make(host_reads=0), "VOID (NEG)")]
    bad = 0
    for name, d, want in cases:
        got = score(d, emit=q, node="gpu01")
        ok = got == want; bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} t2 selftest: {name}: got {got!r} want {want!r}")
    print(f"T2_SELFTEST {'FAIL' if bad else 'PASS'} ({len(cases)} cases)")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest": sys.exit(selftest())
    if len(sys.argv) != 2: sys.exit("usage: t2_score.py BATCH_DIR | --selftest")
    v = score(sys.argv[1])
    sys.exit(2 if v.startswith("VOID") else 0)
