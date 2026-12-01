# pilot_cal.py CAL_BATCH BASE_CELLS OUT_CELLS: pick --be-ctas per target rate from be_solo GB/s (calibration batch), write cells.
# W: copy16 vs stream48 at ~1, 2, 4 TB/s and unthrottled x persist {none, own-buffer window 30.5 MiB}.
# R: gemm512 (rotate-B 4) vs stream256 at 5 rates ~0.3-3 TB/s (log-spaced), no windows.
import json, os, re, sys
cal, base, out = sys.argv[1:4]
r = {}
for d in os.listdir(cal):
    try: m = json.load(open(os.path.join(cal, d, "meta.json")))
    except (OSError, ValueError): continue
    k = re.match(r"cal(\d+)_(\d+)$", str(m.get("cell", "")))
    g = (m.get("be_solo") or {}).get("gbps") if isinstance(m.get("be_solo"), dict) else None
    if k and isinstance(g, (int, float)) and g == g: r.setdefault(int(k.group(1)), {})[int(k.group(2))] = g / 1e3   # TB/s
def pick(S, t): return min(r[S], key=lambda n: abs(r[S][n] - t))
for S in (48, 256): print(f"calibration stream{S}: " + " ".join(f"N={n}:{v:.3f}TB/s" for n, v in sorted(r.get(S, {}).items())))
if 48 not in r or 256 not in r: sys.exit("calibration incomplete")
cp = "--mode pilot --hp copy16 --be stream48 --hp-rotate-b 1 --reps 16"
lines = open(base).read().rstrip("\n").split("\n")
for t in (1.0, 2.0, 4.0, None):
    n, tag = (pick(48, t), f"{t:g}T") if t else (None, "max")
    ct = f" --be-ctas {n}" if n else ""
    print(f"W {tag}: N={n or 'all'} ({r[48][n]:.3f} TB/s)" if n else "W max: unthrottled")
    lines += [f"CELL w{tag}_none {cp}{ct}", f"CELL w{tag}_win {cp}{ct} --persist real --P 30.5"]
for t in (0.3, 0.53, 0.95, 1.69, 3.0):
    n = pick(256, t); print(f"R {t:g}: N={n} ({r[256][n]:.3f} TB/s)")
    lines.append(f"CELL r{t:g}T --mode pilot --hp gemm512 --be stream256 --be-ctas {n} --hp-rotate-b 4 --reps 16")
open(out, "w").write("\n".join(lines) + "\n")
