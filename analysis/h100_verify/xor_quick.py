#!/usr/bin/env python3
"""xor_quick.py: EXPLORATORY label + rank-1 + hash probe on one cold-axis data.tsv.
Not a confirmation. Thresholds are descriptive (mid=657 from the pooled modes, ~566/748).
usage: python3 xor_quick.py data.tsv [--mid 657] [--seed 1]
"""
import sys, argparse, time
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("tsv")
ap.add_argument("--mid", type=float, default=657.0)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
t0 = time.time()

cols = ["axis", "chunk", "window", "page4k", "line", "cycles", "ran", "smid_actual"]
df = pd.read_csv(a.tsv, sep="\t", usecols=cols, engine="c",
                 dtype={"axis": "category", "chunk": "int32", "window": "int32", "page4k": "int32",
                        "line": "int32", "cycles": "float32", "ran": "int8", "smid_actual": "int32"})
n_all = len(df)
df = df[(df["axis"] == "cold") & (df["ran"] == 1)]
print(f"[load] rows total={n_all} cold&ran={len(df)} ({time.time()-t0:.0f}s)")

page_id = (df["chunk"].values.astype(np.int64) * 64 + df["window"].values) * 64 + df["page4k"].values
line_id = page_id * 128 + df["line"].values
sm = df["smid_actual"].values.astype(np.int64)
cell = sm * (1 << 40) + line_id
g = pd.DataFrame({"cell": cell, "lat": df["cycles"].values}).groupby("cell", sort=True)["lat"]
med = g.median()
cnt = g.size()
cells = med.index.values
lat_med = med.values
reps = cnt.values
c_sm = cells // (1 << 40)
c_line = cells % (1 << 40)
c_page = c_line // 128
print(f"[cells] n={len(cells)} reps/cell min={reps.min()} median={int(np.median(reps))} max={reps.max()}")
amb = np.abs(lat_med - a.mid) < 25
print(f"[cells] ambiguous (median within 25 of {a.mid}): {amb.mean():.4f}")
lab = (lat_med >= a.mid).astype(np.int8)
print(f"[cells] far fraction: {lab.mean():.4f}")

# page label per (sm,page): majority of lines; also within-page line agreement
d = pd.DataFrame({"sm": c_sm, "page": c_page, "lab": lab})
pg = d.groupby(["sm", "page"])["lab"].agg(["mean", "size"]).reset_index()
full = pg[pg["size"] == 4]
agree = ((full["mean"] == 0) | (full["mean"] == 1)).mean() if len(full) else float("nan")
p = d["lab"].mean()
exp_agree = p ** 4 + (1 - p) ** 4
print(f"[page] (sm,page) with 4 lines: {len(full)}; all-4-lines-agree={agree:.4f} vs independent-chance={exp_agree:.4f}")
pg["lab"] = (pg["mean"] >= 0.5).astype(np.int8)

sms = np.sort(pg["sm"].unique())
pages = np.sort(pg["page"].unique())
si = {s: i for i, s in enumerate(sms)}
pi = {q: i for i, q in enumerate(pages)}
M = np.full((len(pages), len(sms)), -1, dtype=np.int8)
M[pg["page"].map(pi).values, pg["sm"].map(si).values] = pg["lab"].values
print(f"[matrix] pages={len(pages)} sms={len(sms)} missing cells={(M < 0).sum()}")

# rank-1 test: XOR every SM column with the reference SM column
ref = 0
refcol = M[:, ref]
frac = np.zeros(len(sms))
for j in range(len(sms)):
    v = (M[:, j] >= 0) & (refcol >= 0)
    frac[j] = (M[v, j] ^ refcol[v]).mean() if v.any() else np.nan
bins = np.histogram(frac[~np.isnan(frac)], bins=10, range=(0, 1))[0]
near0 = int(np.sum(frac < 0.1)); near1 = int(np.sum(frac > 0.9)); mid_ = len(sms) - near0 - near1
print(f"[rank1] fraction of pages where SM differs from ref SM {sms[ref]}: 10-bin hist {bins.tolist()}")
print(f"[rank1] SMs ~same as ref (<0.1)={near0}  ~opposite (>0.9)={near1}  in-between={mid_}")
rng = np.random.RandomState(a.seed)
Ms = M.copy()
for j in range(len(sms)):
    rng.shuffle(Ms[:, j])
fr0 = np.array([(Ms[:, j] ^ Ms[:, ref]).mean() for j in range(len(sms))])
n0 = int(np.sum(fr0 < 0.1)); n1 = int(np.sum(fr0 > 0.9))
print(f"[rank1] NULL (pages shuffled within each SM): same={n0} opposite={n1} in-between={len(sms)-n0-n1}")
side = (frac > 0.5).astype(int)
print(f"[rank1] side sizes: {int((side==0).sum())} / {int((side==1).sum())}")
home = refcol.copy(); home[home < 0] = 0
pred = home[:, None] ^ side[None, :]
v = M >= 0
mism = float((pred[v] != M[v]).mean())
print(f"[rank1] rank-1 reconstruction mismatch over all cells: {mism:.4f} (null expectation ~0.5)")

# hash: home(page) vs bits 12..20 of in-chunk offset; exhaustive over 512 XOR masks + per-chunk constant
chunk = pages // (64 * 64)
window = (pages // 64) % 64
p4k = pages % 64
off = window * 65536 + p4k * 4096
B = np.stack([(off >> b) & 1 for b in range(12, 21)], axis=1).astype(np.int64)
masks = np.array([[(m >> k) & 1 for k in range(9)] for m in range(512)], dtype=np.int64)
par = (B @ masks.T) % 2
idx = rng.permutation(len(pages))
tr = np.zeros(len(pages), bool); tr[idx[: len(pages) // 2]] = True
te = ~tr
chunks = np.unique(chunk)
res = []
for m in range(512):
    pr = par[:, m]
    acc_tr = acc_te = 0.0; ntr = nte = 0
    c_const = {}
    for c in chunks:
        sel = chunk == c
        x = (home[sel & tr] ^ pr[sel & tr])
        if x.size == 0: continue
        cc = int(x.mean() >= 0.5)
        c_const[c] = cc
        acc_tr += (x == cc).sum(); ntr += x.size
        y = (home[sel & te] ^ pr[sel & te])
        acc_te += (y == cc).sum(); nte += y.size
    res.append((acc_te / max(nte, 1), acc_tr / max(ntr, 1), m))
res.sort(reverse=True)
def mname(m):
    return "^".join(f"b{12+k}" for k in range(9) if (m >> k) & 1) or "(none)"
print("[hash] top 6 linear masks by HELD-OUT accuracy (per-chunk constant fit on train pages only):")
for te_acc, tr_acc, m in res[:6]:
    print(f"   test={te_acc:.4f} train={tr_acc:.4f}  home = {mname(m)} ^ c(chunk)")
# DGNA nonlinear b13 ^ (b12 & ~b15)
nl = (B[:, 1] ^ (B[:, 0] & (1 - B[:, 3]))) % 2
acc = []
for tmask in (tr, te):
    s = 0; n = 0
    for c in chunks:
        sel = chunk == c
        x = home[sel & tr] ^ nl[sel & tr]
        if x.size == 0: continue
        cc = int(x.mean() >= 0.5)
        y = home[sel & tmask] ^ nl[sel & tmask]
        s += (y == cc).sum(); n += y.size
    acc.append(s / max(n, 1))
print(f"[hash] DGNA nonlinear b13^(b12&~b15)^c(chunk): train={acc[0]:.4f} test={acc[1]:.4f}")
print(f"[hash] chance for a random predictor ~0.50; best-of-512 selection inflates the top mask, so compare to a shuffle:")
sh = home.copy(); rng.shuffle(sh)
best_null = 0
for m in range(512):
    pr = par[:, m]; s = 0; n = 0
    for c in chunks:
        sel = chunk == c
        x = sh[sel & tr] ^ pr[sel & tr]
        if x.size == 0: continue
        cc = int(x.mean() >= 0.5)
        y = sh[sel & te] ^ pr[sel & te]
        s += (y == cc).sum(); n += y.size
    best_null = max(best_null, s / max(n, 1))
print(f"[hash] best held-out accuracy over 512 masks with SHUFFLED home labels (null): {best_null:.4f}")
print(f"[done] {time.time()-t0:.0f}s")