#!/usr/bin/env python3
# mech_feas.py <batch> | --selftest   Smoke scorer (MECH Amendment 2 item 6): mech_score.py --feasibility only, never outcomes.
import contextlib, io, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mech_score as M
def main(a):
    if a == ["--selftest"]:
        rc = M.selftest(); M.SCORER_COMMIT = "TEST"; buf = io.StringIO()
        with contextlib.redirect_stdout(buf): r1 = main([M._batch(tempfile.mkdtemp(), {})]); r2 = main(["x", "y"])
        bad = [w for w in ("s_mem", " k=", "yield", "share", "Spearman", "H1", "VERDICT") if w in buf.getvalue()]
        ok = rc == 0 and r1 == 0 and r2 == 1 and not bad and "FEASIBILITY" in buf.getvalue()
        print(f"{'PASS' if ok else 'FAIL'} mech_feas: feasibility only, no outcome field, extra args refused {bad}"); return 0 if ok else 1
    a = [x for x in a if x != "--feasibility"]
    if len(a) != 1 or a[0].startswith("-"): print("REFUSED: usage mech_feas.py <batch> | --selftest (feasibility only)"); return 1
    if M.SCORER_COMMIT is None:
        cp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "COMMIT")
        M.SCORER_COMMIT = open(cp).read().strip() if os.path.isfile(cp) else None
    return M.feasibility(a[0])
if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
