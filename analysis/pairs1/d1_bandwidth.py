# EXPLORATORY, DESIGN-ONLY (PAIRS2 D1). Not a registered effect; not in SHA256SUMS.
# Per real_gemm512_* cell: hp solo time, clock, be calls/s, bytes/call, B_be, duty_on_frac,
# per-process be_busy_frac (mean over co rows), distinct algo_id. stdlib only.
# usage: python d1_bandwidth.py RUN_DIR OUT_CSV
import csv, json, os, re, statistics as st, sys

run, out = sys.argv[1], sys.argv[2]
pat = re.compile(r"^\d+_real_gemm512_(.+)_c\d+_a\d+$")

def f(x):
    try:
        v = float(x); return v if v == v else None
    except (TypeError, ValueError):
        return None

def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None

cells = {}
for d in sorted(os.listdir(run)):
    m = pat.match(d)
    if not m: continue
    c = cells.setdefault(m.group(1), {"hp": [], "clk": [], "rate": [], "duty": [], "busy": [], "s": [], "sc": [], "sm": [], "algo_be": set(), "algo_hp": set(), "shape": None, "n": 0})
    p = os.path.join(run, d)
    try:
        meta = json.load(open(os.path.join(p, "meta.json")))
        for g in meta.get("gemms", []) or []:
            key = "algo_hp" if str(g.get("part")) == "A" or "512" in str(g.get("name")) else "algo_be"
            c[key].add(str(g.get("algo", "absent")))
            if key == "algo_be": c["shape"] = (g.get("M"), g.get("N"), g.get("K"), g.get("name"))
    except (OSError, ValueError):
        pass
    try:
        rows = list(csv.DictReader(open(os.path.join(p, "results.csv"))))
    except OSError:
        continue
    c["n"] += 1
    co = [r for r in rows if r.get("phase") == "co"]
    for r in rows:
        if r.get("phase") == "solo":
            c["hp"].append(f(r.get("hp_ms_median"))); c["clk"].append(f(r.get("sm_cyc_per_ns")))
    for r in co:
        c["rate"].append(f(r.get("be_gemms_per_s"))); c["duty"].append(f(r.get("duty_on_frac")))
    for r in rows:
        if r.get("phase") == "summary": c["s"].append(f(r.get("slowdown"))); c["sc"].append(f(r.get("slowdown_clockcorr")))
        if r.get("phase") == "summary" and f(r.get("slowdown")) is not None and f(r.get("clock_ratio_A")):
            c["sm"].append(1 + f(r["slowdown"]) - 1 / f(r["clock_ratio_A"]))   # s_mem = (s+1) - 1/kappa
    b = [f(r.get("be_busy_frac")) for r in co]; b = [x for x in b if x is not None]
    if b: c["busy"].append(sum(b) / len(b))

hdr = ["cell", "n_proc", "be_name", "M", "N", "K", "t_c_ms", "sm_cyc_per_ns", "be_calls_per_s", "bytes_per_call_MiB",
       "B_be_TBps", "duty_on_frac", "busy_proc_median", "s_summary_median", "s_clockcorr_median", "algo_be", "algo_hp", "s_mem_median"]
res = []
for k, c in sorted(cells.items()):
    M, N, K, nm = c["shape"] or (None, None, None, None)
    by = 2 * (M * K + K * N + M * N) if None not in (M, N, K) else None
    rate = med(c["rate"])
    bbe = by * rate / 1e12 if by and rate else None
    res.append([k, c["n"], nm, M, N, K, med(c["hp"]), med(c["clk"]), rate, by / 2**20 if by else None, bbe,
                med(c["duty"]), med(c["busy"]), med(c["s"]), med(c["sc"]), "|".join(sorted(c["algo_be"])) or "absent", "|".join(sorted(c["algo_hp"])) or "absent", med(c["sm"])])
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(hdr); w.writerows(res)

def s(x): return "NA" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))
print("cell | n | t_c ms | calls/s | MiB/call | B_be TB/s | duty_on | busy | s | s_clockcorr")
for r in res[:12]:
    print(" | ".join(s(r[i]) for i in (0, 1, 6, 8, 9, 10, 11, 12, 13, 14)))
if all(r[8] is None for r in res): print("be_gemms_per_s EMPTY in all cells: stop")

# ---- STOP C model block (design-only). Units: MiB = 2**20 B; TB/s = 1e12 B/s; ms = 1e-3 s. ----
MiB, TB = 2**20, 1e12
A_MiB, B_MiB, Gm, Gn, C_MiB, L_TBps = 4.0, 32.0, 4, 32, 50.0, 0.43
def Q_MiB(sa, sb): return A_MiB * (1 + (Gn - 1) * (1 - sa)) + B_MiB * (1 + (Gm - 1) * (1 - sb))
def s_E(r, tc, g_us, bp, sa=None, sb=None):
    Tc_us = C_MiB * MiB / (r * TB) * 1e6                      # T_c = C/r, s -> us
    sig = min(1.0, Tc_us / g_us)                               # knee: sigma = 1 above g
    q = Q_MiB(sig if sa is None else sa, sig if sb is None else sb)
    bh = (bp - r) * TB                                         # beta_hp = beta_peak - B_be, B/s
    t = max(tc, q * MiB / bh * 1e3) if bh > 0 else float("inf")  # ms
    return t / tc - 1, sig, q
def s_QL(r, k, bp):
    rho = (r + L_TBps) / bp
    return k * rho / (1 - rho) if rho < 1 else float("inf")
MEAS = 17 if "--smem" in sys.argv else 13
off = [x for x in res if x[0].endswith("_off") and x[10]]
ref = [x for x in off if x[0] == "gateup1_off"][0]
for bp in (3.35, 3.0):
    rho = (ref[10] + L_TBps) / bp; k = ref[MEAS] * (1 - rho) / rho
    lo, hi = 1e-3, 1e4                                          # bisection on g (s_E increases with g)
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        (lo, hi) = (mid, hi) if s_E(ref[10], ref[6], mid, bp)[0] < ref[MEAS] else (lo, mid)
    g = (lo * hi) ** 0.5; reach = abs(s_E(ref[10], ref[6], g, bp)[0] - ref[MEAS]) < 1e-3
    print(f"beta_peak={bp} TB/s  H_QL k={k:.3f}  H_E g={g:.3g} us fit_ok={reach}")
    for x in off:
        e, sig, q = s_E(x[10], x[6], g, bp)
        ea = s_E(x[10], x[6], g, bp, sa=1.0)[0]; eb = s_E(x[10], x[6], g, bp, sb=31.25/32)[0]
        print(f"  {x[0]:20s} B_be={x[10]:.3f} meas={x[MEAS]:.3f} QL={s_QL(x[10], k, bp):.3f} E={e:.3f} sig={sig:.2f} Q={q:.0f} E_Awin={ea:.3f} E_Bwin={eb:.3f}")
