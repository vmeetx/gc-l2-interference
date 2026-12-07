"""Independent worst-case D1 share bound, written from the definition only.
Per co block: D1 moved be_gbps*W bytes over its window W. Outside the probe block H,
assume D1 ran at full solo rate (meta be_solo.gbps). Bytes it must still have moved inside H:
  Bmin = be_gbps*W - solo*(W-H).  D1_in = Bmin/H.  probe_in = n_launch*128e6/H (copy64: 64e6 rd + 64e6 wr).
  share_min = D1_in/(D1_in+probe_in).  Report median per cell, then median of cells, and pooled bytes.
Usage: python bound_indep.py BATCH_DIR CELL [CELL...]"""
import csv, glob, json, os, statistics as st, sys

batch, cells = sys.argv[1], sys.argv[2:]
for cell in cells:
    cellmeds, pool_d, pool_p, pool_h, nblk = [], 0.0, 0.0, 0.0, 0
    for d in sorted(glob.glob(os.path.join(batch, f"*_{cell}_c*_a*"))):
        if not d.endswith(tuple(f"_{cell}_c{i}_a1" for i in range(1, 10))):
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        solo = meta["be_solo"]["gbps"]
        bpl = 2 * meta.get("bytes_per_array", 64000000)
        shares = []
        for r in csv.DictReader(open(os.path.join(d, "results.csv"))):
            if r["phase"] != "co":
                continue
            W = int(r["t_be_stop_ns"]) - int(r["t_be_start_ns"])
            H = int(r["t_hp_stop_ns"]) - int(r["t_hp_start_ns"])
            bmin = float(r["be_gbps"]) * W - solo * (W - H)
            pb = int(r["n_launch"]) * bpl
            shares.append((bmin / H) / (bmin / H + pb / H))
            pool_d += bmin; pool_p += pb; nblk += 1
        cellmeds.append(st.median(shares))
    print(f"{cell}: cells={len(cellmeds)} blocks={nblk} median_of_cell_medians={st.median(cellmeds):.4f} "
          f"pooled={pool_d/(pool_d+pool_p):.4f} min_cell={min(cellmeds):.4f}")
