#!/usr/bin/env python3
"""phaseA.py -- Phase A (blind) for wave-1 S1, under docs/prereg/W1_RESULTS_2026-11-04.md.

Computes: inventory, E3 integrity, F19 block-hash collisions, §8 pmon evidence,
floor-only f_far and floor stall-drop %, and §9 metadata. Computes NO W50 and no
non-floor eviction fraction (§10.2 blinding).

Run:  python -I analysis/w1_phaseA/phaseA.py [DATA_ROOT]
Outputs (written, not printed): phaseA_runs.csv, phaseA_blocks.csv, phaseA_report.md
Console: summaries only.
"""
import csv, hashlib, os, re, statistics as S, sys
from collections import Counter, defaultdict

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"<HOME>\Downloads\w1_gpu02_final"
OUT = os.path.dirname(os.path.abspath(__file__))
BIN_EXPECT = "5a0458a45907eebc"
ROWS_EXPECT = 57344
VP_EXPECT = {"def": "89ac2cae", "seed1": "76d452bb", "seed2": "53954bc0", "seed3": "1155cae5",
             "pe1": "89ac2cae", "pe1ts": "89ac2cae", "stamp": "89ac2cae"}
HIT, STALL = 540, 5000          # §2: eviction = lat_cyc_raw > 540; stalls > 5000 dropped
FAR_LO, FAR_HI = 400, 540       # P1: f_far = fraction of floor hops with 400 < lat < 540

def sha8(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:8]

def parse_runs_txt(p):
    with open(p) as f:
        rd = csv.DictReader(f, delimiter="\t")
        return [r for r in rd]

def read_curve_floor_and_blocks(path):
    """One pass. Returns (n_data_rows, floor_lats, {label: block_sha16}, labels_in_order).
    Only floor latencies are retained; other levels are hashed and discarded (blinding + memory)."""
    n = 0
    floor = []
    blocks = {}
    order = []
    cur = None
    acc = []
    with open(path, newline="") as f:
        rows = (l for l in f if not l.startswith("#"))
        rd = csv.reader(rows)
        hdr = next(rd)
        iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw")
        for r in rd:
            n += 1
            lab = r[iL]
            if lab != cur:
                if cur is not None:
                    blocks[cur] = hashlib.sha256(("|".join(acc)).encode()).hexdigest()[:16]
                cur, acc = lab, []
                order.append(lab)
            acc.append(r[iC])
            if lab == "floor" and int(r[iH]) > 0:
                floor.append(int(r[iC]))
    if cur is not None:
        blocks[cur] = hashlib.sha256(("|".join(acc)).encode()).hexdigest()[:16]
    return n, floor, blocks, order

def pmon_scan(path, own_pid):
    """Returns (n_samples, foreign_pids_present, foreign_pids_active, foreign_active_samples, names)."""
    present, active, act_samples, names = set(), set(), 0, {}
    n = 0
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 7:
                continue
            n += 1
            pid = p[3]
            if pid == "-" or pid == str(own_pid):
                continue
            present.add(pid)
            names[pid] = p[-1]
            sm, mem = p[5], p[6]
            busy = (sm != "-" and float(sm) > 0) or (mem != "-" and float(mem) > 0)
            if busy:
                active.add(pid)
                act_samples += 1
    return n, present, active, act_samples, names

def metadata(stdout_path):
    m = {}
    pat = {
        "device": r"^Device \d+: (.+?)\s*$",
        "src_sha": r"SRC_SHA=(\w+)",
        "clk_line": r"\[CLK\]\s+SM clock = ([\d.]+) GHz",
        "cal_clk": r"\[cal\] SM clock at calibration: ([\d.]+) MHz",
        "uuid": r"GPU (GPU-[0-9a-f-]+)",
    }
    sweep = []
    with open(stdout_path, errors="replace") as f:
        for line in f:
            for k, rx in pat.items():
                if k not in m:
                    g = re.search(rx, line)
                    if g:
                        m[k] = g.group(1)
            g = re.search(r"\[sweep\] SM clock ([\d.]+) MHz", line)
            if g:
                sweep.append(float(g.group(1)))
    m["sweep_clk_n"] = len(sweep)
    if sweep:
        m["sweep_clk_min"], m["sweep_clk_max"] = min(sweep), max(sweep)
        m["sweep_clk_mean"] = sum(sweep) / len(sweep)
    for k in ("driver_version", "cuda_version", "ecc", "mig"):
        m[k] = "NOT RECORDED"
    return m

# ── collect ───────────────────────────────────────────────────────────────────────────────
runs_txt = None
for d in os.listdir(ROOT):
    c = os.path.join(ROOT, d, "runs.txt")
    if os.path.isfile(c):
        runs_txt = c
        break
if not runs_txt:
    sys.exit("runs.txt not found under " + ROOT)

rows_in = parse_runs_txt(runs_txt)
recs = []
block_index = defaultdict(list)   # block_sha16 -> [(run, label)]

for r in rows_in:
    cluster = r["run_dir"]
    name = os.path.basename(cluster.rstrip("/"))
    batch = os.path.basename(os.path.dirname(cluster.rstrip("/")))
    local = os.path.join(ROOT, batch, name)
    mm = re.match(r"^w1_gpu02_(\d+)_([A-Za-z0-9]+?)(?:_r(\d+))?$", name)
    idx = int(mm.group(1)) if mm else -1
    arm = mm.group(2) if mm else "?"
    retry = int(mm.group(3)) if mm and mm.group(3) else 1

    rec = dict(run=name, idx=idx, arm=arm, retry=retry, status=r["status"],
               label=r["label"], bin_hash=r["bin_hash"], gpu_uuid=r["gpu_uuid"],
               start=r["start"], end=r["end"], reason=r["reason"], local_dir=local,
               present=int(os.path.isdir(local)))
    invalid = []

    if not rec["present"]:
        invalid.append("run directory missing locally")
        rec.update(n_rows="", vp_hash="", f_far="", stall_pct="", pmon_n="",
                   foreign_present="", foreign_active="", foreign_active_samples="",
                   foreign_names="", own_pid="", e3_invalid=1, e3_reason="; ".join(invalid))
        recs.append(rec)
        continue

    # E3: binary hash (runs.txt and RUN must both carry it)
    run_file = os.path.join(local, "RUN")
    run_txt = open(run_file).read() if os.path.isfile(run_file) else ""
    g = re.search(r"bin=(\w+)", run_txt)
    rec["run_bin"] = g.group(1) if g else ""
    if r["bin_hash"] != BIN_EXPECT:
        invalid.append("runs.txt bin_hash %s != %s" % (r["bin_hash"], BIN_EXPECT))
    if rec["run_bin"] and rec["run_bin"] != BIN_EXPECT:
        invalid.append("RUN bin=%s != %s" % (rec["run_bin"], BIN_EXPECT))
    g = re.search(r"pid=(\d+)", run_txt)
    own = g.group(1) if g else ""
    rec["own_pid"] = own
    g = re.search(r"warm_delta\s*=\s*(-?[\d.]+)", run_txt)
    rec["warm_delta"] = g.group(1) if g else ""

    # E3: victim path hash
    vp = os.path.join(local, "out", "victim_path.u32")
    rec["vp_hash"] = sha8(vp) if os.path.isfile(vp) else ""
    exp = VP_EXPECT.get(arm)
    if not os.path.isfile(vp):
        invalid.append("victim_path.u32 missing")
    elif exp and rec["vp_hash"] != exp:
        invalid.append("victim_path %s != %s (arm %s)" % (rec["vp_hash"], exp, arm))

    # E3: row count, F19 blocks, floor f_far / stall drop
    cur = os.path.join(local, "out", "evict_curve.csv")
    if not os.path.isfile(cur):
        invalid.append("evict_curve.csv missing")
        rec.update(n_rows="", f_far="", stall_pct="")
    else:
        n, floor, blocks, order = read_curve_floor_and_blocks(cur)
        rec["n_rows"] = n
        rec["n_levels"] = len(order)
        if n != ROWS_EXPECT:
            invalid.append("evict_curve rows %d != %d" % (n, ROWS_EXPECT))
        for lab, bh in blocks.items():
            block_index[bh].append((name, lab))
        kept = [c for c in floor if c <= STALL]
        rec["floor_hops"] = len(floor)
        rec["floor_kept"] = len(kept)
        rec["stall_pct"] = round(100.0 * (len(floor) - len(kept)) / len(floor), 4) if floor else ""
        rec["f_far"] = round(sum(1 for c in kept if FAR_LO < c < FAR_HI) / len(kept), 6) if kept else ""

    # §8: pmon evidence
    pm = os.path.join(local, "pmon.log")
    if os.path.isfile(pm) and own:
        pn, pres, act, acts, names = pmon_scan(pm, own)
        rec.update(pmon_n=pn, foreign_present=len(pres), foreign_active=len(act),
                   foreign_active_samples=acts,
                   foreign_names="|".join(sorted({names[p] for p in pres})))
    else:
        rec.update(pmon_n="", foreign_present="", foreign_active="",
                   foreign_active_samples="", foreign_names="")
        if not os.path.isfile(pm):
            invalid.append("pmon.log missing")

    rec["e3_invalid"] = 1 if invalid else 0
    rec["e3_reason"] = "; ".join(invalid)
    recs.append(rec)

# F19: blocks shared between different files
shared = {bh: v for bh, v in block_index.items() if len({r for r, _ in v}) > 1}

# ── write ─────────────────────────────────────────────────────────────────────────────────
cols = ["run", "idx", "arm", "retry", "status", "label", "bin_hash", "run_bin", "gpu_uuid",
        "start", "end", "own_pid", "warm_delta", "n_rows", "n_levels", "vp_hash",
        "floor_hops", "floor_kept", "stall_pct", "f_far", "pmon_n", "foreign_present",
        "foreign_active", "foreign_active_samples", "foreign_names", "e3_invalid",
        "e3_reason", "reason", "present", "local_dir"]
with open(os.path.join(OUT, "phaseA_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for rec in sorted(recs, key=lambda x: (x["idx"], x["retry"])):
        w.writerow(rec)

with open(os.path.join(OUT, "phaseA_blocks.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["block_sha16", "n_files", "occurrences"])
    for bh, v in sorted(block_index.items()):
        w.writerow([bh, len({r for r, _ in v}), " ".join("%s:%s" % t for t in v)])

# ── console summary only ──────────────────────────────────────────────────────────────────
ver = [r for r in recs if r["status"] == "VERIFIED"]
con = [r for r in recs if r["status"] == "CONTAMINATED"]
print("attempts %d | VERIFIED %d | CONTAMINATED %d | dirs present %d"
      % (len(recs), len(ver), len(con), sum(r["present"] for r in recs)))
print("arms:", dict(sorted(Counter(r["arm"] for r in ver).items())))
print("E3 INVALID: %d" % sum(r["e3_invalid"] for r in recs))
for r in recs:
    if r["e3_invalid"]:
        print("   ! %s: %s" % (r["run"], r["e3_reason"]))
print("row counts distinct:", sorted({r.get("n_rows") for r in recs if r.get("n_rows")}),
      "| levels:", sorted({r.get("n_levels") for r in recs if r.get("n_levels")}))
print("victim_path per arm OK:",
      all(r["vp_hash"] == VP_EXPECT[r["arm"]] for r in recs if r.get("vp_hash") and r["arm"] in VP_EXPECT))
print("F19 blocks: %d distinct, %d shared across files" % (len(block_index), len(shared)))
for bh, v in list(shared.items())[:5]:
    print("   shared %s in %d files: %s" % (bh, len({r for r, _ in v}), " ".join("%s:%s" % t for t in v)[:160]))

print("\n-- §8 pmon (whole-run window) --")
strict = [r for r in ver if (r["foreign_present"] or 0) > 0]
active = [r for r in ver if (r["foreign_active"] or 0) > 0]
print("VERIFIED runs checked: %d" % len(ver))
print("  with ANY foreign process present (strict §8 read): %d" % len(strict))
print("  with an ACTIVE foreign process (runner rule):      %d" % len(active))
print("  foreign process names seen:", sorted({n for r in ver for n in (r["foreign_names"] or "").split("|") if n}))
print("  labels:", dict(sorted(Counter(r["label"] for r in ver).items())))

print("\n-- floor f_far and stall drop, per arm (VERIFIED) --")
print("  %-7s %3s  %-28s  %-22s %s" % ("arm", "n", "f_far mean [min..max]", "stall% mean [max]", "E4"))
by = defaultdict(list)
for r in ver:
    if r["f_far"] != "":
        by[r["arm"]].append(r)
allf = []
for arm in sorted(by):
    v = [x["f_far"] for x in by[arm]]
    s = [x["stall_pct"] for x in by[arm]]
    allf += v
    flag = sum(1 for x in s if x > 1.0)
    print("  %-7s %3d  %.4f [%.4f..%.4f]      %.4f [%.4f]        %s"
          % (arm, len(v), S.mean(v), min(v), max(v), S.mean(s), max(s), flag if flag else "-"))
if allf:
    rng = max(allf) - min(allf)
    print("  f_far range across all VERIFIED runs: %.4f  (P1 needs >= 0.10 -> %s)"
          % (rng, "informative" if rng >= 0.10 else "INCONCLUSIVE, no leverage"))
e4 = [r["run"] for r in ver if r["stall_pct"] != "" and r["stall_pct"] > 1.0]
print("  E4 flagged runs (floor stall drop > 1%%): %d %s" % (len(e4), e4[:10]))

md = metadata(os.path.join(ver[0]["local_dir"], "stdout.log")) if ver else {}
print("\n-- §9 / T4 metadata (first VERIFIED run) --")
for k in ("device", "uuid", "src_sha", "clk_line", "cal_clk", "sweep_clk_n",
          "sweep_clk_min", "sweep_clk_max", "driver_version", "cuda_version", "ecc", "mig"):
    if k in md:
        print("  %-14s %s" % (k, md[k]))
print("\nwrote phaseA_runs.csv, phaseA_blocks.csv in", OUT)
