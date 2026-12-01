#!/usr/bin/env python3
"""window_bw.py (Step 1b, 2026-11-30): window-matched neighbour bandwidth for cuBLAS/twin be cells. ANALYSIS ONLY; no scorer is edited.
Usage: window_bw.py BATCH [BATCH ...] | --selftest        (E1 batch dirs; node from the dir name, as e1_score.node_of)

Measure (REPORT_1a Q4): per co block, B_win = be_gemms_per_s x bytes_per_gemm, where
  be_gemms_per_s = sum over GEMMs of the fraction of each GEMM inside the probe block / block seconds (pairs.cu:1352, :1836 @77653ea)
  bytes_per_gemm = align256(2KM) + align256(2KN) + align256(2MN) from meta.json "be" {M,N,K} (gemm_alloc, blas.cuh:151-162; :1058)
Per process nb_win = mean of B_win over its co blocks; share_win = t2_score.share(ctl, cell with gbps := nb_win) (the frozen
expression, t2_score.py:53-59); sum_win = nb_win + Bp/(1+s2) (e1_score.share_row's peak sum with nb_win). The as-scored share and
sum (be_gbps over the be's own span) are printed beside them.
Per-block error bound (uniform rate inside a GEMM; only the two edge GEMMs can be partial): 2 x bytes_per_gemm / block length, as a
fraction of B_win = 2 / gemm_equiv = 2 / (be_gemms_per_s x block seconds). Distribution per cell: min / median / p90 / max.
VOID block: the stamp ring wrapped (be_count > kRingCap = 65536, pairs.cu:724, :1050), or be_gemms_per_s / block window missing.
CHECK (Veer, 1b): window-matched D1 share at M=8 (E1_p_gu8) lies in [worst-case lower bound, scored share]:
  gpu01 [0.636, 0.670], gpu02 [0.640, 0.673]; the scored end is the share this run computes (must match 0.670/0.673 to 0.0015).
  Outside -> "CHECK FAIL: the measure is wrong". Exit 0 only if every node's check passes.
"""
import csv, json, os, statistics as st, sys, tempfile

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, "..", "e1"), os.path.join(_here, "..", "rw"), os.path.join(_here, "..", "t2"), os.path.join(_here, "..", "pairs4")):
    if _p not in sys.path: sys.path.insert(0, _p)
import e1_score as E1   # noqa: E402
import rw_score as RW   # noqa: E402
import t2_score as T2   # noqa: E402

K_RING = 65536
CHECK = {"gpu01": (0.636, 0.670), "gpu02": (0.640, 0.673)}
SCORED_TOL = 0.0015
GEMM_CELLS = [c for c in E1.P_CELLS if c != "E1_p_str"]


def al(x): return (x + 255) & ~255


def gemm_bytes(meta):
    be = meta.get("be") if isinstance(meta.get("be"), dict) else {}
    try: M, N, K = int(be["M"]), int(be["N"]), int(be["K"])
    except (KeyError, TypeError, ValueError): return None
    return al(2 * K * M) + al(2 * K * N) + al(2 * M * N)


def blocks(d):
    """per co block: (B_win GB/s or None, error-bound fraction or None, void reason or '')"""
    try: meta = json.load(open(os.path.join(d, "meta.json")))
    except (OSError, ValueError): meta = {}
    gb = gemm_bytes(meta); out = []
    for x in csv.DictReader(open(os.path.join(d, "results.csv"))):
        if x.get("phase") != "co": continue
        f = RW.P4.fnum
        gps, cnt, t0, t1 = f(x.get("be_gemms_per_s")), f(x.get("be_count")), f(x.get("t_hp_start_ns")), f(x.get("t_hp_stop_ns"))
        if gb is None: out.append((None, None, "no be M/N/K in meta.json")); continue
        if RW.fin(cnt) and cnt > K_RING: out.append((None, None, f"ring wrap be_count={int(cnt)}")); continue
        if not (RW.fin(gps) and RW.fin(t0) and RW.fin(t1) and t1 > t0 and gps > 0): out.append((None, None, "be_gemms_per_s or block window missing")); continue
        out.append((gps * gb / 1e9, 2.0 / (gps * (t1 - t0) * 1e-9), ""))
    return out


def load(batch):
    by = {c: [] for c in [E1.P_CTL] + GEMM_CELLS}
    for r in csv.DictReader(open(os.path.join(batch, "index.csv"))):   # the same filter as e1_score.load
        c = r.get("cell")
        if c not in by or r.get("label") not in E1.POOL or r.get("status", "OK") != "OK": continue
        d = os.path.join(batch, r["subdir"])
        if not os.path.isfile(os.path.join(d, "results.csv")): continue
        p = T2.proc(d)
        if c != E1.P_CTL:
            bl = blocks(d); good = [b for b in bl if not b[2]]
            p["nb_win"] = RW.mean([b[0] for b in good]) if good else None
            p["eb"] = [b[1] for b in good]; p["void"] = [b[2] for b in bl if b[2]]; p["nblk"] = len(bl)
        by[c].append(p)
    return by


def q(v, f):
    v = sorted(v); return v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))] if v else None


def node_eval(by, node, out, rng=None):
    ctl = by[E1.P_CTL]; bp = E1.probe_solo(ctl) if ctl else None
    out(f"[{node}] probe_solo={RW.fmt(None if bp is None else bp / 1e9)} GB/s n_ctl={len(ctl)}")
    res = {}
    for c in GEMM_CELLS:
        v = by[c]
        if not v or bp is None: out(f"[{node}]   {c}: no data"); continue
        win = [{"s2": p["s2"], "gbps": p["nb_win"]} for p in v if RW.fin(p.get("nb_win")) and RW.fin(p.get("s2"))]
        sh_sc, sh_w = T2.share(ctl, v), (T2.share(ctl, win) if win else None)
        s2, nb, nbw = E1.m_of(v, "s2"), E1.m_of(v, "gbps"), E1.m_of(v, "nb_win")
        sum_sc = nb * 1e9 + bp / (1 + s2) if None not in (nb, s2) else None
        sum_w = nbw * 1e9 + bp / (1 + s2) if None not in (nbw, s2) else None
        eb = [e for p in v for e in p["eb"]]; nv = sum(len(p["void"]) for p in v); nb_all = sum(p["nblk"] for p in v)
        tb = lambda s: RW.fmt(None if s is None else s / 1e12)
        out(f"[{node}]   {c}: n={len(v)} nb_scored={RW.fmt(nb)} nb_win={RW.fmt(nbw)} GB/s share_scored={RW.fmt(sh_sc)} share_win={RW.fmt(sh_w)} "
            f"sum_scored={tb(sum_sc)} sum_win={tb(sum_w)} TB/s")
        out(f"[{node}]   {c}: error_bound_frac min={RW.fmt(q(eb, 0))} median={RW.fmt(q(eb, .5))} p90={RW.fmt(q(eb, .9))} max={RW.fmt(q(eb, 1))} "
            f"blocks={len(eb)} void={nv}/{nb_all}" + (f" ({sorted(set(r for p in v for r in p['void']))})" if nv else ""))
        res[c] = (sh_sc, sh_w)
    lo, sc_ref = (rng or CHECK)[node]
    sh_sc, sh_w = res.get("E1_p_gu8", (None, None))
    if sh_sc is None or sh_w is None: out(f"[{node}] CHECK FAIL: E1_p_gu8 share undefined"); return False
    if abs(sh_sc - sc_ref) > SCORED_TOL:
        out(f"[{node}] CHECK FAIL: scored share {sh_sc:.4f} != reference {sc_ref} (wrong batch or loader)"); return False
    ok = lo <= sh_w <= sh_sc
    out(f"[{node}] CHECK {'PASS' if ok else 'FAIL'}: window-matched D1 share at M=8 {sh_w:.4f} in [{lo}, {sh_sc:.4f}]"
        + ("" if ok else " -> the measure is wrong"))
    return ok


def run(batches, out=print, rng=None):
    try: nodes = {E1.node_of(b): b for b in batches}
    except E1.Bad as e: out(f"FAIL {e}"); return 2
    ok = True
    for n, b in sorted(nodes.items()):
        out(f"[{n}] batch {b}"); ok &= node_eval(load(b), n, out, rng)
    out("WINDOW_BW " + ("PASS" if ok else "FAIL")); return 0 if ok else 1


# ---- selftest: e1_score._batch (real results/launches schema via rw_score._proc), then co rows get the window columns ----
def _augment(batch, gps_of, M=8, wrap_block=None):
    """gps_of(cell) -> be_gemms_per_s for that cell's co rows; block window 100 ms; wrap_block = (cell, block) with be_count 70000"""
    gb = al(2 * 4096 * M) + al(2 * 4096 * 28672) + al(2 * M * 28672)
    for r in csv.DictReader(open(os.path.join(batch, "index.csv"))):
        if r["cell"] not in GEMM_CELLS: continue
        d = os.path.join(batch, r["subdir"]); rp = os.path.join(d, "results.csv")
        rows = list(csv.DictReader(open(rp))); fn = list(rows[0].keys())
        for k in ("be_gemms_per_s", "be_count"):
            if k not in fn: fn.append(k)
        for i, x in enumerate(rows):   # the probe block window (t_hp_*) is rw_score._proc's own: s2 is computed from it
            if x.get("phase") != "co": continue
            x["be_gemms_per_s"], x["be_count"] = repr(gps_of(r["cell"])), "500"
            if wrap_block == (r["cell"], i): x["be_gemms_per_s"], x["be_count"] = "1e9", "70000"
        with open(rp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
        mp = os.path.join(d, "meta.json"); m = json.load(open(mp)); m["be"] = {"name": "gateup8", "M": M, "N": 28672, "K": 4096}; json.dump(m, open(mp, "w"))
    return gb


def selftest():
    tmp = tempfile.mkdtemp(); ok = []; buf = []
    sink = buf.append
    gb = al(2 * 4096 * 8) + al(2 * 4096 * 28672) + al(2 * 8 * 28672)
    if gb != 235405312: print(f"SELFTEST FAIL bytes_per_gemm {gb} != 235405312"); return 1
    spec = {"E1_p_gu8": (0.60, 2342.0, 2020.0)}
    # scored share = 2.342/(2.342 + 1.0/1.6) = 0.7894 (e1_score selftest numbers). nb_win 2000 GB/s -> 2.0/(2.0+0.625) = 0.7619
    rng = {"gpu01": (0.75, 0.7894)}
    b = E1._batch(tmp, "gpu01", spec); _augment(b, lambda c: 2000e9 / gb)
    rc = run([b], sink, rng); txt = "\n".join(buf)
    ok.append(("known_answer_pass", rc == 0 and "share_win=0.761" in txt and "CHECK PASS" in txt, txt))
    # error bound recomputed independently from the batch's own co rows: 2 / (gps x block seconds)
    d8 = [os.path.join(b, r["subdir"]) for r in csv.DictReader(open(os.path.join(b, "index.csv"))) if r["cell"] == "E1_p_gu8"]
    exp = sorted(2.0 / (2000e9 / gb * (float(x["t_hp_stop_ns"]) - float(x["t_hp_start_ns"])) * 1e-9)
                 for d in d8 for x in csv.DictReader(open(os.path.join(d, "results.csv"))) if x.get("phase") == "co")
    got = [W for W in (b_[1] for d in d8 for b_ in blocks(d))]
    ok.append(("error_bound_value", len(exp) > 0 and all(abs(a - c) < 1e-12 for a, c in zip(exp, sorted(got)))
               and f"median={RW.fmt(q(exp, .5))}" in txt, f"exp={exp[:3]} got={sorted(got)[:3]}\n{txt}"))
    buf.clear()
    b = E1._batch(tmp, "gpu01", spec); _augment(b, lambda c: 2600e9 / gb)   # window rate ABOVE the scored rate: share_win > scored -> must fail
    rc = run([b], sink, rng); txt = "\n".join(buf)
    ok.append(("above_scored_must_fail", rc == 1 and "CHECK FAIL" in txt and "the measure is wrong" in txt, txt))
    buf.clear()
    b = E1._batch(tmp, "gpu01", spec); _augment(b, lambda c: 1000e9 / gb)   # below the worst-case bound -> fail
    rc = run([b], sink, rng); txt = "\n".join(buf)
    ok.append(("below_bound_must_fail", rc == 1 and "CHECK FAIL" in txt, txt))
    buf.clear()
    b = E1._batch(tmp, "gpu01", spec); _augment(b, lambda c: 2000e9 / gb, wrap_block=("E1_p_gu8", 1))   # wrapped block voided; answer unchanged
    rc = run([b], sink, rng); txt = "\n".join(buf)
    ok.append(("ring_wrap_voided", rc == 0 and "share_win=0.761" in txt and "ring wrap be_count=70000" in txt and "void=" in txt, txt))
    buf.clear()
    b = E1._batch(tmp, "gpu01", spec); _augment(b, lambda c: 2000e9 / gb)
    rc = run([b], sink, {"gpu01": (0.75, 0.70)}); txt = "\n".join(buf)
    ok.append(("scored_reference_mismatch_fails", rc == 1 and "wrong batch or loader" in txt, txt))
    for n, g, t in ok: print(f"SELFTEST {n} {'PASS' if g else 'FAIL'}" + ("" if g else "\n" + t))
    a = all(x[1] for x in ok); print("SELFTEST PASS" if a else "SELFTEST FAIL"); return 0 if a else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--selftest"]: sys.exit(selftest())
    if not a: print(__doc__, file=sys.stderr); sys.exit(2)
    sys.exit(run(a))
