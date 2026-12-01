#!/usr/bin/env python3
"""MECHX exploratory analysis (MECH Step 2 slim pilot; src/pairs/mechx_cells.md). NO prereg, NO verdict.
Usage: mechx_explore.py BATCH_DIR [OUT_DIR] | --selftest

Per cell: n processes, solo BW (meta be_solo.gbps: the neighbour alone on B, measured in-process; pairs.cu mode_ab), co-run nominal
BW (be_gbps), share vs the copy64 probe with the frozen RW formula (t2_score.share: Bnb / (Bnb + Bp/(1+s2)), Bp from MECHX_p_ctl),
the twin's bytes-in-flight formula (meta gemms[].twin_bif_total) with bif_formula exact/upper_bound (7 known instances, twin.cuh twin_bif_upper_bound),
measured residency (meta gemms[].twin_residency), and an info flag when nominal + probe co-run BW > 3.35 TB/s.
MECHX2a (src/pairs/mechx2a_cells.md): cells <prefix>_p_* use <prefix>_p_ctl (probe), <prefix>_g_* use <prefix>_g_ctl (P1 gemm512);
adds the over-peak sum, the proportional prediction from solo rates, P1's s / s_mem, and the lever level with its band rule.
Writes OUT_DIR/mechx.csv (default: the batch dir) and, if matplotlib is importable, mechx_share_vs_solo.png (D1, stream, anchor marked).
Prints 'VERDICT NONE (EXPLORATORY)'.
"""
import csv, json, os, random, sys, tempfile

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, "..", "rw"), os.path.join(_here, "..", "t2"), os.path.join(_here, "..", "pairs4")):
    if _p not in sys.path: sys.path.insert(0, _p)
import rw_score as RW   # noqa: E402
import t2_score as T2   # noqa: E402

POOL = ("CLEAN", "TENANT_IDLE")
CTL = "MECHX_p_ctl"
COLS = ["cell", "kind", "hp", "mode", "vec", "unroll", "ctas_per_sm", "n", "solo_gbps", "co_gbps", "share", "s2_probe", "bif_total_bytes",
        "bif_formula", "res_ctas_per_sm_max", "res_conc_min", "res_conc_max", "over_peak_info", "weight_addrs_distinct",
        # MECHX2a additions
        "hp_solo_gbps", "hp_co_gbps", "over_peak_sum_gbps", "prop_share_pred", "s_hp", "smem_hp", "lever_level", "lever_in"]
# Probe solo BW (hp_solo_gbps, probe cells): in-batch probe control cell (<prefix>_p_ctl), 2 x arr bytes (copy64 reads + writes
# its array) / solo_ms per launch, mean over its processes (same Bp as the frozen share formula, t2_score.share).
# Proportional prediction: solo_nb / (solo_nb + probe_solo), both solo. Over-peak sum: co-run nominal + probe co-run BW (Bp/(1+s2)).
# P1 (gemm512) cells: s_hp = s1 and smem_hp = s1 + 1 - 1/kappa per process (t2_score.proc), mean; no BW columns (compute-bound hp).
LEVER_BAND = (2214.2, 2447.3)   # mechx2a_cells.md header: +-5% of 2330.77 GB/s (L1/L2 solos in mechx_1645.csv); L3/L4 provisional


def grp_of(c):
    parts = c.split("_")
    return parts[1] if len(parts) > 1 and parts[1] in ("p", "g") else "p"


def ctl_of(c):
    return f"{c.split('_')[0]}_{grp_of(c)}_ctl"


def kind_of(c):
    k = {"MECHX_d1": "d1", "MECHX_str": "stream", "MECHX_anchor": "anchor", CTL: "probe_ctl"}.get(c)
    if k: return k
    if c.endswith("_ctl"): return "ctl"
    if c.endswith("_d1"): return "d1"
    return "twin" if "_tw_" in c else "other"


def meta_of(d):
    try: return json.load(open(os.path.join(d, "meta.json")))
    except (OSError, ValueError): return {}


def be_gemm(m):
    g = m.get("gemms")
    if isinstance(g, list):
        for x in g:
            if isinstance(x, dict) and x.get("part") in ("B", "ALL"): return x
    return {}


def load(batch):
    by, metas = {}, {}
    for r in csv.DictReader(open(os.path.join(batch, "index.csv"))):
        if r.get("label") not in POOL or r.get("status", "OK") != "OK": continue
        d = os.path.join(batch, r["subdir"])
        if not os.path.isfile(os.path.join(d, "results.csv")): continue
        by.setdefault(r["cell"], []).append(T2.proc(d)); metas.setdefault(r["cell"], []).append(meta_of(d))
    return by, metas


def analyse(batch):
    by, metas = load(batch)
    ctl = by.get(CTL, [])
    rows = []
    for c in sorted(by):
        if kind_of(c) in ("ctl", "probe_ctl"): continue
        ctl = by.get(ctl_of(c), []); p1 = grp_of(c) == "g"
        ms = metas[c]; gs = [be_gemm(m) for m in ms]
        solo = RW.mean([RW.P4.fnum((m.get("be_solo") or {}).get("gbps")) for m in ms])
        co = RW.mean([p["gbps"] for p in by[c] if RW.fin(p.get("gbps"))])
        sh = T2.share(ctl, by[c]) if ctl and not p1 else None
        s2 = RW.mean([p["s2"] for p in by[c] if RW.fin(p.get("s2"))])
        bp = None if p1 else RW.mean([2 * p["arr"] / (p["solo_ms"] * 1e-3) for p in ctl if RW.fin(p.get("arr")) and RW.fin(p.get("solo_ms")) and p["solo_ms"] > 0])
        peak = psum = hco = prop = None
        if None not in (co, s2, bp):
            hco = bp / (1 + s2) / 1e9; psum = co + hco; peak = psum * 1e9 > RW.B_PEAK
        if None not in (solo, bp): prop = solo / (solo + bp / 1e9)
        res = [g.get("twin_residency") for g in gs if isinstance(g.get("twin_residency"), dict)]
        tw = [g for g in gs if g.get("path", "").startswith("twin")]
        mode = vec = un = cs = ""
        if tw:
            t = tw[0].get("twin", "")
            kv = dict(x.split("=", 1) for x in t.split() if "=" in x)
            mode, vec, un, cs = kv.get("mode", ""), kv.get("vec", ""), kv.get("unroll", ""), kv.get("ctas_per_sm", "")
        lev = next((x[1:] for x in c.split("_") if len(x) == 2 and x[0] == "L" and x[1].isdigit()), "") if p1 else ""
        lin = "" if not lev else (lev in ("1", "2") or (solo is not None and LEVER_BAND[0] <= solo <= LEVER_BAND[1]))
        rows.append({"cell": c, "kind": kind_of(c), "hp": "P1" if p1 else "probe", "ctas_per_sm": cs,
                     "hp_solo_gbps": None if bp is None else bp / 1e9, "hp_co_gbps": hco, "over_peak_sum_gbps": psum, "prop_share_pred": prop,
                     "s_hp": RW.mean([p["s1"] for p in by[c] if RW.fin(p.get("s1"))]) if p1 else None,
                     "smem_hp": RW.mean([p["smem"] for p in by[c] if RW.fin(p.get("smem"))]) if p1 else None,
                     "lever_level": lev, "lever_in": lin,
                     "mode": mode, "vec": vec, "unroll": un, "n": len(by[c]),
                     "solo_gbps": solo, "co_gbps": co, "share": sh, "s2_probe": s2,
                     "bif_total_bytes": RW.mean([RW.P4.fnum(g.get("twin_bif_total")) for g in tw]) if tw else None,
                     "bif_formula": ("upper_bound" if any(str(g.get("bif_formula", "")).startswith("upper") for g in tw) else "exact") if tw else "",
                     "res_ctas_per_sm_max": max((r.get("ctas_per_sm_max", 0) for r in res), default=None),
                     "res_conc_min": min((r.get("max_concurrent_per_sm_min", 0) for r in res), default=None),
                     "res_conc_max": max((r.get("max_concurrent_per_sm_max", 0) for r in res), default=None),
                     "over_peak_info": peak, "weight_addrs_distinct": len({g.get("weight_addr") for g in gs if g.get("weight_addr")})})
    return rows, sum(len(v) for k, v in by.items() if k.endswith("_ctl"))


def write(rows, out):
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "mechx.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        for r in rows: w.writerow({k: ("" if r.get(k) is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k])) for k in COLS})
    png = None
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for k, mk, lab in (("twin", "o", "twin (gemv/stream x vec x unroll)"), ("d1", "*", "D1 (cuBLAS gateup1)"),
                           ("stream", "s", "RW stream"), ("anchor", "D", "twin_stream at stream params")):
            pts = [(r["solo_gbps"], r["share"]) for r in rows if r["kind"] == k and r["hp"] == "probe" and RW.fin(r["solo_gbps"]) and RW.fin(r["share"])]
            if pts: ax.scatter([a for a, _ in pts], [b for _, b in pts], marker=mk, s=90 if k != "twin" else 30, label=lab)
        ax.set_xlabel("neighbour solo bandwidth (GB/s, nominal)"); ax.set_ylabel("share vs copy64 probe")
        ax.set_title("MECHX (EXPLORATORY, one node)"); ax.legend(fontsize=8); fig.tight_layout()
        png = os.path.join(out, "mechx_share_vs_solo.png"); fig.savefig(png, dpi=120); plt.close(fig)
    except Exception as e:   # matplotlib missing on the cluster is fine; the CSV is the product
        png = f"none ({type(e).__name__})"
    return p, png


def run(batch, out=None, say=print):
    rows, nctl = analyse(batch)
    p, png = write(rows, out or batch)
    say(f"MECHX batch {batch}: probe ctl n={nctl}, {len(rows)} cells -> {p}; plot: {png}")
    for r in rows:
        say(f"  {r['cell']}: n={r['n']} solo={RW.fmt(r['solo_gbps'])} share={RW.fmt(r['share'])} bif={RW.fmt(r['bif_total_bytes'])} "
            f"{r['bif_formula']} conc={r['res_conc_min']}-{r['res_conc_max']} over_peak={r['over_peak_info']} "
            f"sum={RW.fmt(r['over_peak_sum_gbps'])} prop={RW.fmt(r['prop_share_pred'])} probe_solo={RW.fmt(r['hp_solo_gbps'])} "
            f"s_P1={RW.fmt(r['s_hp'])} smem_P1={RW.fmt(r['smem_hp'])} lever={r['lever_level']}:{r['lever_in']}")
    say("VERDICT NONE (EXPLORATORY)")
    return rows


# ---- selftest: synthetic batch (rw_score._proc writes the real results/launches schema) ----
def _batch(tmp):
    batch = os.path.join(tempfile.mkdtemp(dir=tmp), "runs", "gated_gpu01_g0_x"); os.makedirs(batch)
    spec = {CTL: (0.0, 0.0, None), "MECHX_d1": (0.60, 2342.0, None), "MECHX_str": (0.50, 2300.0, None),
            "MECHX_anchor": (0.50, 2300.0, ("stream", 16, 4)), "MECHX_tw_gemv_v16_u4": (0.60, 2342.0, ("gemv", 16, 4)),
            "MECHX_tw_stream_v4_u1": (0.20, 900.0, ("stream", 4, 1)),
            # MECHX2a P1 group (own control): L1 solo 2310 (in band), L3 solo 1980 (out of band -> dropped)
            "MECHX2_g_ctl": (0.0, 0.0, None), "MECHX2_g_d1": (0.30, 2342.0, None),
            "MECHX2_g_tw_L1_v16_u4_c2": (0.25, 2100.0, ("gemv", 16, 4)), "MECHX2_g_tw_L3_v16_u8_c3": (0.28, 1800.0, ("gemv", 16, 8))}
    rows, rnd = [], random.Random(3)
    for c, (s, gb, tw) in spec.items():
        for i in range(6):
            sub = f"{c}_{i}"; d = os.path.join(batch, sub)
            RW._proc(d, "rw_p_x", s + (rnd.uniform(-1e-4, 1e-4) if c == CTL else rnd.uniform(-0.002, 0.002)), 1.0, gb, 1000 * i, solo_ms=RW.PSOLO)
            m = json.load(open(os.path.join(d, "meta.json")))
            m["be_solo"] = {"gbps": gb * 1.1 if gb else None}
            g = {"name": "gateup1", "part": "B", "weight_addr": str(140000000000 + 4096 * i), "path": "cublasGemmEx"}
            if tw:
                ub = (tw[1], tw[2], tw[0]) in UB_7
                g.update(path="twin_" + tw[0], twin=f"mode={tw[0]} vec={tw[1]} unroll={tw[2]} ctas_per_sm=2 threads=256",
                         twin_bif_total=184 * 256 * tw[2] * tw[1], bif_formula="upper_bound (x)" if ub else "exact",
                         twin_residency={"ctas_per_sm_max": 2, "max_concurrent_per_sm_min": 2, "max_concurrent_per_sm_max": 2})
            if c != CTL: m["gemms"] = [g]
            json.dump(m, open(os.path.join(d, "meta.json"), "w"))
            rows.append({"cell": c, "label": "CLEAN", "subdir": sub, "status": "OK"})
    with open(os.path.join(batch, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "label", "subdir", "status"]); w.writeheader(); w.writerows(rows)
    return batch


UB_7 = {(16, 8, "stream"), (16, 4, "stream"), (16, 2, "gemv"), (8, 8, "gemv"), (8, 8, "stream"), (8, 4, "gemv"), (4, 8, "gemv")}   # mirrors twin.cuh (fixture only)


def selftest():
    tmp = tempfile.mkdtemp(); ok = True
    b = _batch(tmp); lines = []
    rows = {r["cell"]: r for r in run(b, out=os.path.join(tmp, "out"), say=lines.append)}
    def chk(name, cond):
        nonlocal ok; ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'} mechx selftest: {name}")
    chk("8 cells (both controls excluded)", len(rows) == 8)
    chk("probe solo BW = Bp from probe ctl (1000 GB/s)", abs(rows["MECHX_d1"]["hp_solo_gbps"] - 1000) < 5)
    chk("over-peak sum = 2342 + 1000/1.6 = 2967 +-5", abs(rows["MECHX_d1"]["over_peak_sum_gbps"] - 2967) < 5)
    chk("proportional prediction = 2576.2/(2576.2+1000) = 0.720 +-0.003", abs(rows["MECHX_d1"]["prop_share_pred"] - 2576.2 / 3576.2) < 0.003)
    chk("P1 cells: s and s_mem reported, no share/BW columns", RW.fin(rows["MECHX2_g_d1"]["s_hp"]) and RW.fin(rows["MECHX2_g_d1"]["smem_hp"])
        and rows["MECHX2_g_d1"]["share"] is None and rows["MECHX2_g_d1"]["hp_solo_gbps"] is None)
    chk("P1 s from its own control (0.30 +-0.01)", abs(rows["MECHX2_g_d1"]["s_hp"] - 0.30) < 0.01)
    chk("lever L1 in, L3 solo 1980 out of band", rows["MECHX2_g_tw_L1_v16_u4_c2"]["lever_in"] is True and rows["MECHX2_g_tw_L3_v16_u8_c3"]["lever_in"] is False)
    chk("probe cells have no lever level", rows["MECHX_d1"]["lever_level"] == "")
    chk("D1 share = 2.342/(2.342+1.0/1.6) = 0.789 +-0.003", abs(rows["MECHX_d1"]["share"] - 2.342 / (2.342 + 0.625)) < 0.003)
    chk("stream share 0.775 +-0.003", abs(rows["MECHX_str"]["share"] - 2.3 / (2.3 + 1 / 1.5)) < 0.003)
    chk("solo BW from be_solo (1.1 x nominal)", abs(rows["MECHX_d1"]["solo_gbps"] - 2342 * 1.1) < 1)
    chk("anchor (stream v16 u4) flagged upper_bound", rows["MECHX_anchor"]["bif_formula"] == "upper_bound")
    chk("gemv v16 u4 exact (7/24 list)", rows["MECHX_tw_gemv_v16_u4"]["bif_formula"] == "exact")
    chk("stream v4 u1 exact", rows["MECHX_tw_stream_v4_u1"]["bif_formula"] == "exact")
    chk("bif total 184x256x4x16", rows["MECHX_tw_gemv_v16_u4"]["bif_total_bytes"] == 184 * 256 * 4 * 16)
    chk("residency logged", rows["MECHX_anchor"]["res_conc_max"] == 2)
    chk("6 distinct weight addresses per cell", rows["MECHX_d1"]["weight_addrs_distinct"] == 6)
    chk("over-peak info false at 2.97 TB/s", rows["MECHX_d1"]["over_peak_info"] is False)
    chk("CSV written with header", open(os.path.join(tmp, "out", "mechx.csv")).readline().strip().split(",") == COLS)
    chk("verdict line is NONE", lines[-1] == "VERDICT NONE (EXPLORATORY)")
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: sys.exit(selftest())
    if not 2 <= len(sys.argv) <= 3: print(__doc__); sys.exit(2)
    run(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
    sys.exit(0)
