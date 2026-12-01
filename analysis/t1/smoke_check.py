#!/usr/bin/env python3
"""T1 SMOKE check (never a score). Usage: smoke_check.py BATCH_DIR | --selftest
Every SMOKE_plant_<x> process must exit non-zero AND log 'FAIL <assert>' for its check; SMOKE_pass must exit 0 and log
PASS for every new check. Verdict: SMOKE_OK only if every row holds; else SMOKE_BROKEN listing each miss.
"""
import csv, os, sys

PLANT = {"uuid": "UUID_SELFCHECK", "nan_before": "NAN_BEFORE_TIMING", "nan_after": "NAN_AFTER_CORUN",
         "spin_smid": "CLK_SPIN_A_SMID", "spin_starve": "CLK_SPIN_A_VALID", "mapped_reads": "STOP_MAPPED_READS",
         "refill": "NAN_REFILL_TIMING"}
PASS_NEED = ["NAN_COUNTER_LIVE", "NAN_BEFORE_TIMING", "NAN_REFILL_TIMING", "NAN_AFTER_CORUN", "CLK_SPIN_A_SMID",
             "CLK_SPIN_A_VALID", "STOP_MAPPED_READS", "LT_CPU_REF"]


def check(batch):
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    seen, miss = set(), []
    for r in idx:
        c = r.get("cell", "")
        if not c.startswith("SMOKE_"):
            continue
        a = os.path.join(batch, r["subdir"], "asserts.txt")
        txt = open(a, errors="replace").read() if os.path.isfile(a) else ""
        rc = r.get("exit_code", "")
        if c == "SMOKE_pass":
            seen.add(c)
            if rc != "0":
                miss.append(f"{c}: exit {rc} (want 0)")
            for n in PASS_NEED:
                if f"PASS {n}" not in txt:
                    miss.append(f"{c}: no 'PASS {n}'")
            bad = [l.split()[1] for l in txt.splitlines() if l.startswith("FAIL ") and len(l.split()) > 1]
            if bad:   # negative arm: the unplanted process must pass every check
                miss.append(f"{c}: unplanted process failed {','.join(bad)}")
            if "INFO UUID_SELFCHECK NOPIN" in txt or "PASS UUID_SELFCHECK" not in txt:
                miss.append(f"{c}: UUID not pinned/checked")
        elif c.startswith("SMOKE_plant_"):
            x = c[len("SMOKE_plant_"):]
            seen.add(c)
            if x not in PLANT:
                miss.append(f"{c}: unknown plant")
                continue
            if rc in ("", "0"):
                miss.append(f"{c}: exit {rc or 'none'} (want non-zero)")
            fails = [l.split()[1] for l in txt.splitlines() if l.startswith("FAIL ") and len(l.split()) > 1]
            if not fails:
                miss.append(f"{c}: plant passed (no FAIL line; want FAIL {PLANT[x]})")
            elif fails[0] != PLANT[x]:
                miss.append(f"{c}: failed with {fails[0]} (want exactly {PLANT[x]})")
    for c in ["SMOKE_pass"] + [f"SMOKE_plant_{x}" for x in PLANT]:
        if c not in seen:
            miss.append(f"{c}: never ran")
    for m in miss:
        print("MISS", m)
    v = "SMOKE_OK" if not miss else f"SMOKE_BROKEN ({len(miss)} misses)"
    print(f"VERDICT {v} batch {os.path.basename(os.path.normpath(batch))}")
    return v


def selftest():
    import tempfile
    def make(break_one, wrong=False, neg_fail=False):
        t = tempfile.mkdtemp(prefix="smk_")
        rows = ["cell,cycle,subdir,exit_code,label,duration_s,gpu_uuid,status,attempt,flags,pid,proc_starttime,gpu_index"]
        cells = [("SMOKE_pass", "0", "".join(f"PASS {n}\n" for n in PASS_NEED) + "PASS UUID_SELFCHECK\n"
                  + ("FAIL NAN_AFTER_CORUN\n" if neg_fail else ""))]
        for x, n in PLANT.items():
            fired = not (break_one and x == "refill")
            code = "LT_CPU_REF" if (wrong and x == "nan_after") else n
            cells.append((f"SMOKE_plant_{x}", "3" if fired else "0", f"FAIL {code}\n" if fired else f"PASS {n}\n"))
        for k, (c, rc, a) in enumerate(cells):
            os.makedirs(os.path.join(t, f"p{k}"))
            open(os.path.join(t, f"p{k}", "asserts.txt"), "w").write(a)
            rows.append(f"{c},1,p{k},{rc},CLEAN,1,GPU-x,OK,1,,{k},{k},0")
        open(os.path.join(t, "index.csv"), "w").write("\n".join(rows) + "\n")
        return t
    ok1 = check(make(False)) == "SMOKE_OK"
    ok2 = check(make(True)).startswith("SMOKE_BROKEN")
    print(f"{'PASS' if ok1 else 'FAIL'} smoke selftest: all plants fire")
    print(f"{'PASS' if ok2 else 'FAIL'} smoke selftest: PLANTED refill plant silent -> BROKEN")
    ok3 = check(make(False, wrong=True)).startswith("SMOKE_BROKEN")
    print(f"{'PASS' if ok3 else 'FAIL'} smoke selftest: PLANTED nan_after fails with a different code -> BROKEN")
    ok4 = check(make(False, neg_fail=True)).startswith("SMOKE_BROKEN")
    print(f"{'PASS' if ok4 else 'FAIL'} smoke selftest: PLANTED unplanted process logs a FAIL (exit 0) -> BROKEN")
    ok3 = ok3 and ok4
    print(f"SMOKE_SELFTEST {'PASS' if ok1 and ok2 and ok3 else 'FAIL'}")
    return 0 if ok1 and ok2 and ok3 else 1


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    if len(sys.argv) != 2:
        sys.exit("usage: smoke_check.py BATCH_DIR | --selftest")
    sys.exit(0 if check(sys.argv[1]) == "SMOKE_OK" else 1)   # BROKEN -> non-zero: the job stops there
