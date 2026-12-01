#!/usr/bin/env python3
"""d1_join.py (2026-11-30) DIAGNOSTIC checker for d1trace.h output (d1_launch.cu stdout or cupti_inject.so file).

  d1_join.py check TRACE --expect plain|green|harness --sms 92 [--calls 10]
      Joins ACT and CB records by correlation id and prints one LAUNCH line per D1 launch (harness kernels k_* / spin_log are
      listed as OWN and left out), DISTINCT configs, kernels per call, then the verdicts. Exit 0 only if every check passes:
        ROUTES   ROUTES_AGREE | ROUTE_DISAGREE (name, grid, block or regs differ for any joined launch: stop)
                 | ROUTE_MISSING route=activity (CB without ACT, or activity refused): reported with ctx, check CONTINUES
                 | ROUTE_MISSING route=callback (ACT without CB, or callback refused): FAIL, the job stops
        ATTRIB   ATTRIBUTED | UNATTRIBUTED
                 plain:   every D1 launch in the primary context (CTXID primary), ctx_sms = the full device
                 green:   CTXID greenB differs from primary and from greenA, greenB sms == --sms, every D1 launch in greenB
                 harness: every D1 launch in a context announced by GREENCTX with sms == --sms
        SANITY   SANITY_OK | FIELD_INSANE (grid/block >= 1, threads per block <= 1024, 1 <= regs <= 255, smem >= 0,
                 static + dynamic <= 228 KiB, dur_ns > 0, name present; d1_launch: every call 0..calls-1 has >= 1 D1 launch)
  d1_join.py compare A_TRACE B_TRACE --label A,B
      DISTINCT D1 configs (name, grid, block, regs, smem_static, smem_dyn) of two checked traces: MATCH or MISMATCH <field>.
  d1_join.py --selftest
"""
import os, re, sys, tempfile

OWN = re.compile(r"^(void_)?(k_[A-Za-z0-9_]+|spin_log)\b")
KV = re.compile(r"(\w+)=(\S+)")
SMEM_MAX = 228 * 1024


def parse(path):
    act, cb, green, ctxid, refused = {}, {}, {}, {}, []
    for ln in open(path, errors="replace"):
        ln = ln.rstrip("\n")
        if ln.startswith("CUPTI_REFUSED"): refused.append(ln); continue
        tag = ln.split(" ", 1)[0]
        if tag not in ("ACT", "CB", "GREENCTX", "CTXID"): continue
        d = dict(KV.findall(ln))
        if tag == "ACT": act[int(d["corr"])] = d
        elif tag == "CB": cb[int(d["corr"])] = d
        elif tag == "GREENCTX": green[d["ctx_id"]] = int(d["sms"])
        else: ctxid[d["kind"]] = (d["ctx_id"], int(d["sms"]))
    return act, cb, green, ctxid, refused


def i3(s): return [int(x) for x in s.split(",")]


def ctxids(path):
    """CTXID lines of a d1_launch trace: {kind: ctx_id}"""
    return {k: v[0] for k, v in parse(path)[3].items()}


def step2_ctx(step1_path, step2_path):
    """Step 2 condition (Veer 2026-11-30): green B's ctx id must differ from step 1's plain (primary) ctx id. CUPTI ids are
    per process, so this cross-process test is weak on its own; check() also requires B to differ from the primary and A
    ids inside the same step-2 process."""
    p, g = ctxids(step1_path).get("primary"), ctxids(step2_path).get("greenB")
    if p is None or g is None or p == g:
        return "UNATTRIBUTED step1_plain_ctx_id=%s step2_greenB_ctx_id=%s" % (p, g), 1
    return "CTX_DISTINCT step1_plain_ctx_id=%s step2_greenB_ctx_id=%s" % (p, g), 0


def check(path, expect, sms, calls=None, node="unset"):
    act, cb, green, ctxid, refused = parse(path)
    out, fails = [], []
    max_act = max(act) if act else -1
    corrs = sorted(set(act) | set(cb))
    # ROUTE_MISSING rule: a launch seen by the callback route but not by activity is reported with its context and the check
    # continues on the callback route (activity is the route known to go blind in green contexts). A launch seen by activity
    # but not by the callback route, or a refused callback route, fails (the callback route is required). ROUTE_DISAGREE fails.
    disagree, act_missing, cb_missing, tail_lost, launches = [], [], [], 0, []
    act_refused = [r for r in refused if r.split()[1:2] == ["activity"]]
    cb_refused = [r for r in refused if r.split()[1:2] == ["callback"]]
    for c in corrs:
        a, b = act.get(c), cb.get(c)
        if a and b:
            for f in ("name", "grid", "block", "regs"):
                if a[f] != b[f]: disagree.append("corr=%d %s act=%s cb=%s" % (c, f, a[f], b[f]))
            launches.append((c, a, b))
        elif b:
            launches.append((c, None, b))
            if expect == "harness" and not act_refused and c > max_act: tail_lost += 1
            else: act_missing.append("corr=%d %s ctx_id=%s ctx_sms=%s" % (c, b["name"], b["ctx_id"], b["ctx_sms"]))
        else:
            launches.append((c, a, None))
            cb_missing.append("corr=%d %s ctx_id=%s" % (c, a["name"], a["ctx_id"]))
    d1 = [(c, a, b) for c, a, b in launches if not OWN.match((a or b)["name"])]
    own = len(launches) - len(d1)
    dist, per_call, insane, unattr = {}, {}, [], []
    prim = ctxid.get("primary", (None, 0)); gA = ctxid.get("greenA", (None, 0)); gB = ctxid.get("greenB", (None, 0))
    if expect == "green":
        if gB[0] is None or gB[0] == prim[0] or gB[0] == gA[0]: unattr.append("greenB ctx id %s not distinct (primary %s, greenA %s)" % (gB[0], prim[0], gA[0]))
        if gB[1] != sms: unattr.append("greenB sms=%s != %d" % (gB[1], sms))
    for c, a, b in d1:
        r = a or b
        g, bl, regs = i3(r["grid"]), i3(r["block"]), int(r["regs"])
        ss, sd = int(r["smem_static"]), int(r["smem_dyn"])
        ctx = (a or b)["ctx_id"]; csms = int(b["ctx_sms"]) if b else -1
        dur = int(a["dur_ns"]) if a else -1
        call = (b or a)["call"]
        sfx = "_harness" if expect == "harness" else ""
        for route, rr in (("activity", a), ("callback", b)):   # PROMPT.txt format: one line per launch per route
            if not rr: continue
            out.append("LAUNCH node=%s route=%s%s ctx=%s call=%s name=%s grid=%s block=%s regs=%s smem_static=%s smem_dyn=%s dur_ns=%s ctx_id=%s green_ctx_id=%s"
                       % (node, route, sfx, expect, rr["call"], rr["name"], rr["grid"], rr["block"], rr["regs"], rr["smem_static"], rr["smem_dyn"],
                          rr.get("dur_ns", "na"), rr["ctx_id"], rr["ctx_id"] if (rr["ctx_id"] in green or rr["ctx_id"] == gB[0]) else "none"))
        k = (r["name"], r["grid"], r["block"], regs, ss, sd); dist[k] = dist.get(k, 0) + 1
        per_call.setdefault(call, []).append(r["name"])
        if min(g) < 1 or min(bl) < 1 or bl[0] * bl[1] * bl[2] > 1024 or not 1 <= regs <= 255 or ss < 0 or sd < 0 or ss + sd > SMEM_MAX \
           or (a and dur <= 0) or r["name"] in ("", "?"):
            insane.append("corr=%d %s" % (c, r["name"]))
        if expect == "plain" and (ctx != prim[0] or (b and csms != prim[1])): unattr.append("corr=%d ctx %s sms %s (primary %s/%s)" % (c, ctx, csms, prim[0], prim[1]))
        if expect == "green" and (ctx != gB[0] or (b and csms != sms)): unattr.append("corr=%d ctx %s sms %s (greenB %s)" % (c, ctx, csms, gB[0]))
        if expect == "harness" and (green.get(ctx) != sms or (b and csms != sms)): unattr.append("corr=%d ctx %s sms %s (green ctxs %s)" % (c, ctx, csms, green))
    if not d1: insane.append("no D1 launch recorded")
    if calls is not None:
        miss = [i for i in range(calls) if str(i) not in per_call]
        if miss: insane.append("calls without a D1 launch: %s" % miss)
    for k, n in sorted(dist.items(), key=lambda kv: -kv[1]):
        out.append("DISTINCT name=%s grid=%s block=%s regs=%d smem_static=%d smem_dyn=%d launches=%d" % (k + (n,)))
    kpc = sorted({len(set(v)) for v in per_call.values()})
    out.append("KERNELS_PER_CALL distinct_names_per_call=%s calls=%d d1_launches=%d own_launches=%d" % (kpc, len(per_call), len(d1), own))
    for r in refused: out.append(r)
    if disagree: out.append("ROUTE_DISAGREE " + "; ".join(disagree[:5])); fails.append("routes")
    if cb_refused or cb_missing:
        out.append("ROUTE_MISSING route=callback ctx=%s refused=%d launches_missing=%d %s (STOP)" % (expect, len(cb_refused), len(cb_missing), "; ".join(cb_missing[:5])))
        fails.append("routes")
    if act_refused or act_missing:
        out.append("ROUTE_MISSING route=activity ctx=%s refused=%d launches_missing=%d %s (continuing on callback route)" % (expect, len(act_refused), len(act_missing), "; ".join(act_missing[:5])))
    if not (disagree or cb_refused or cb_missing or act_refused or act_missing):
        out.append("ROUTES_AGREE joined=%d harness_tail_cb_only=%d" % (sum(1 for _, a, b in launches if a and b), tail_lost))
    out.append("UNATTRIBUTED " + "; ".join(unattr[:5]) if unattr else "ATTRIBUTED")
    out.append("FIELD_INSANE " + "; ".join(insane[:5]) if insane else "SANITY_OK")
    if unattr: fails.append("attrib")
    if insane: fails.append("sanity")
    out.append("CHECK %s %s" % ("PASS" if not fails else "FAIL", ",".join(fails)))
    return "\n".join(out), (0 if not fails else (3 if "routes" in fails and disagree else 1))


def distinct(path, expect="harness"):
    act, cb, *_ = parse(path)
    s = set()
    for c in set(act) | set(cb):
        r = act.get(c) or cb.get(c)
        if OWN.match(r["name"]): continue
        s.add((r["name"], r["grid"], r["block"], r["regs"], r["smem_static"], r["smem_dyn"]))
    return s


def compare(pa, pb, la, lb):
    A, B = distinct(pa), distinct(pb)
    if A == B: return "MATCH %s=%s (%d distinct D1 configs)" % (la, lb, len(A)), 0
    fields = ["name", "grid", "block", "regs", "smem_static", "smem_dyn"]
    diff = set()
    for a in A:
        for b in B:
            if a[0] == b[0] or len(A) == len(B) == 1:
                diff |= {fields[i] for i in range(6) if a[i] != b[i]}
    return "MISMATCH %s vs %s fields=%s only_%s=%s only_%s=%s" % (la, lb, sorted(diff) or ["name"], la, sorted(A - B), lb, sorted(B - A)), 1


def selftest():
    t = tempfile.mkdtemp(); ok = []
    def w(n, lines): p = os.path.join(t, n); open(p, "w").write("\n".join(lines) + "\n"); return p
    k = "name=sm90_gemv_bf16 grid=224,1,1 block=128,1,1 regs=96 smem_static=0 smem_dyn=1024"
    g = ["CTXID kind=primary ctx_id=1 sms=132", "CTXID kind=greenA ctx_id=2 sms=40", "CTXID kind=greenB ctx_id=3 sms=92"]
    good = g + ["CB corr=%d call=%d %s ctx_id=3 ctx_sms=92" % (10 + i, i, k) for i in range(2)] + \
               ["ACT corr=%d call=%d %s dur_ns=5000 ctx_id=3" % (10 + i, i, k) for i in range(2)]
    r, rc = check(w("good", good), "green", 92, 2); ok.append(("green_pass", rc == 0 and "ROUTES_AGREE" in r and "ATTRIBUTED" in r, r))
    bad = [x.replace("regs=96", "regs=90") if x.startswith("ACT corr=11") else x for x in good]
    r, rc = check(w("dis", bad), "green", 92, 2); ok.append(("route_disagree", rc == 3 and "ROUTE_DISAGREE corr=11 regs" in r, r))
    same = [x.replace("ctx_id=3 sms=92", "ctx_id=1 sms=92") if x.startswith("CTXID kind=greenB") else x for x in good]
    r, rc = check(w("same", same), "green", 92, 2); ok.append(("unattributed_same_id", rc != 0 and "UNATTRIBUTED greenB ctx id 1 not distinct" in r, r))
    ins = [x.replace("block=128,1,1", "block=2048,1,1") for x in good]
    r, rc = check(w("ins", ins), "green", 92, 2); ok.append(("field_insane", rc != 0 and "FIELD_INSANE" in r, r))
    miss = [x for x in good if not x.startswith("CB corr=11")]
    r, rc = check(w("miss", miss), "green", 92, 2); ok.append(("callback_missing_stops", rc != 0 and "ROUTE_MISSING route=callback" in r and "corr=11" in r, r))
    amiss = [x for x in good if not x.startswith("ACT corr=11")]
    r, rc = check(w("amiss", amiss), "green", 92, 2); ok.append(("activity_missing_continues", rc == 0 and "ROUTE_MISSING route=activity ctx=green" in r and "ctx_id=3 ctx_sms=92" in r, r))
    ablind = [x for x in good if not x.startswith("ACT")] + ["CUPTI_REFUSED activity CUPTI_ERROR_INSUFFICIENT_PRIVILEGES"]
    r, rc = check(w("ablind", ablind), "green", 92, 2); ok.append(("activity_refused_continues", rc == 0 and "refused=1 launches_missing=2" in r, r))
    cref = [x for x in good if not x.startswith("CB")] + ["CUPTI_REFUSED callback CUPTI_ERROR_UNKNOWN"]
    r, rc = check(w("cref", cref), "green", 92, 2); ok.append(("callback_refused_stops", rc != 0 and "ROUTE_MISSING route=callback ctx=green refused=1" in r, r))
    h = ["GREENCTX ctx_id=2 sms=40", "GREENCTX ctx_id=3 sms=92", "CB corr=5 call=-1 name=k_stamp(unsigned_long_long*) grid=1,1,1 block=1,1,1 regs=16 smem_static=0 smem_dyn=0 ctx_id=3 ctx_sms=92",
         "ACT corr=5 call=-1 name=k_stamp(unsigned_long_long*) grid=1,1,1 block=1,1,1 regs=16 smem_static=0 smem_dyn=0 dur_ns=900 ctx_id=3"] + \
        ["CB corr=%d call=-1 %s ctx_id=3 ctx_sms=92" % (20 + i, k) for i in range(3)] + ["ACT corr=%d call=-1 %s dur_ns=5000 ctx_id=3" % (20 + i, k) for i in range(2)]
    hp = w("h", h)
    r, rc = check(hp, "harness", 92); ok.append(("harness_tail", rc == 0 and "harness_tail_cb_only=1" in r and "own_launches=1" in r, r))
    r, rc = compare(w("good2", good), hp, "green", "harness"); ok.append(("compare_match", rc == 0 and r.startswith("MATCH"), r))
    r, rc = compare(w("ins2", ins), hp, "green", "harness"); ok.append(("compare_mismatch_block", rc == 1 and "fields=['block']" in r, r))
    ref = good + ["CUPTI_REFUSED activity CUPTI_ERROR_INSUFFICIENT_PRIVILEGES"]
    r, rc = check(w("ref", ref), "green", 92, 2); ok.append(("refused_reported", rc == 0 and "CUPTI_REFUSED activity" in r and "route=activity" in r, r))
    r, rc = check(w("good3", good), "green", 92, 2, node="gpu02")
    ok.append(("launch_lines_per_route", rc == 0 and r.count("LAUNCH node=gpu02 route=activity ctx=green") == 2 and r.count("LAUNCH node=gpu02 route=callback ctx=green") == 2
               and "green_ctx_id=3" in r, r))
    r, rc = check(hp, "harness", 92, node="gpu01"); ok.append(("launch_lines_harness_routes", "route=callback_harness" in r and "route=activity_harness" in r, r))
    s1 = w("s1", ["CTXID kind=primary ctx_id=1 sms=132"])
    r, rc = step2_ctx(s1, w("s2", good)); ok.append(("step2_ctx_distinct", rc == 0 and r.startswith("CTX_DISTINCT"), r))
    r, rc = step2_ctx(w("s1b", ["CTXID kind=primary ctx_id=3 sms=132"]), w("s2b", good)); ok.append(("step2_ctx_same_unattributed", rc == 1 and r.startswith("UNATTRIBUTED"), r))
    r, rc = step2_ctx(w("s1c", ["TRACE activity=1 callback=1"]), w("s2c", good)); ok.append(("step2_ctx_missing_unattributed", rc == 1 and "step1_plain_ctx_id=None" in r, r))
    for n, g_, r in ok: print("SELFTEST %s %s%s" % (n, "PASS" if g_ else "FAIL", "" if g_ else "\n" + r))
    good_all = all(x[1] for x in ok); print("SELFTEST PASS" if good_all else "SELFTEST FAIL"); return 0 if good_all else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--selftest"]: sys.exit(selftest())
    if len(a) >= 4 and a[0] == "check" and a[2] == "--expect":
        sms = int(a[a.index("--sms") + 1]) if "--sms" in a else 92
        calls = int(a[a.index("--calls") + 1]) if "--calls" in a else None
        node = a[a.index("--node") + 1] if "--node" in a else "unset"
        r, rc = check(a[1], a[3], sms, calls, node); print(r); sys.exit(rc)
    if len(a) == 3 and a[0] == "step2ctx":
        r, rc = step2_ctx(a[1], a[2]); print(r); sys.exit(rc)
    if len(a) == 5 and a[0] == "compare" and a[3] == "--label":
        la, lb = a[4].split(","); r, rc = compare(a[1], a[2], la, lb); print(r); sys.exit(rc)
    print(__doc__, file=sys.stderr); sys.exit(2)
