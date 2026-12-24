"""Summarize saved simulator scores only. No HDF5 access or metric computation.

Usage from a project checkout:
  python discussion/03-simulator-study/build_evidence.py . NEW_DIRECTORY
Use a new destination. Python 3.10+ with matplotlib for the optional scientific figures.
"""
import argparse
import csv
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("project", type=Path)
parser.add_argument("destination", type=Path)
parser.add_argument("--no-figures", action="store_true")
args = parser.parse_args()
out = args.destination
out.mkdir(parents=True, exist_ok=False)
root = args.project / "output"
sim = root / "simulator"
dec = sim / "sim_to_real_distance/all_turns_20261221_193303"
ref = root / "noise_floor/neighbouring_turns_20261002_175852"
conv = sim / "analysis/unit_conversion_mean"
temporal = root / "perturbation/temporal_20260923_175125_279651"
matched = root / "perturbation/unbiased_perturbation_mmd_20261116_191351/unbiased"
control = sim / "analysis/v2ce_decomposition"
files = {}
metrics = ["mmd_rbf75", "swd", "mmd_rbf15", "mmd_rbf03", "chamfer"]
models = ["v2e", "v2ce"]
sources = ["adjacent", *models]
recordings = [f"F{i}" for i in range(1, 6)]


def read(p):
    data = p.read_bytes()
    files[p.relative_to(args.project).as_posix()] = hashlib.sha256(data).hexdigest()
    return data.decode("utf-8-sig")


def rows(p):
    return list(csv.DictReader(read(p).splitlines()))


def save(name, items):
    with (out / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def confirm(condition, detail):
    if not condition:
        raise ValueError(detail)


def same(x, y, label):
    confirm(math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-12),
            f"{label}: {x} vs {y}")


def dist(m, v):
    return math.sqrt(max(0.0, v)) if m.startswith("mmd") else v


def avg_input(m, row, prefix=""):
    col = "distance_squared" if m.startswith("mmd") else "distance"
    v = float(row[prefix + col])
    confirm(math.isfinite(v), (m, row))
    return v


def interpolate(points, target):
    # Only the first increasing branch of each first-turn temporal-offset curve.
    for (a, u), (b, v) in zip(points, points[1:]):
        if u <= target <= v and v > u:
            return a, b, u, v, a + (target-u) * (b-a) / (v-u)
    raise ValueError(f"Unbracketed phase target {target}")


manifest = read(dec / "run_config.yaml")
read(ref / "run_config.yaml")
read(conv / "run_config.yaml")
read(control / "run_config.yaml")
periods = {f.upper(): int(t) for f, t in re.findall(
    r"optical_chopper_data_(f[1-5]):\s+real_path:.*?rotation_period_us: (\d+)", manifest, re.S)}
confirm(len(periods) == 5 and "windows_per_turn: 40" in manifest and "window_us: 5000" in manifest,
        "Check recording metadata")
summary = {(r["speed"], r["metric"]): r for r in rows(dec / "summary.csv")}
turns = {(r["trial"][-2:].upper(), r["metric"], r["simulator"], int(r["turn"])): r
         for r in rows(dec / "per_turn.csv")}
pairs = defaultdict(list)
for r in rows(ref / "per_pair.csv"):
    pairs[r["trial"][-2:].upper(), r["metric"]].append(r)
floor = {(r["trial"][-2:].upper(), r["metric"]): r for r in rows(ref / "summary.csv")}
rates = {(r["frequency"].upper(), r["source"]): r for r in rows(sim / "event_rate_summary.csv")}
conversions = {(r["recording"].upper(), r["metric"], r["source"]): r
               for r in rows(conv / "conversions.csv")}
cross = rows(conv / "rotation_crosswalk.csv")
controls = rows(control / "per_window.csv")
scores, byturn, coverage, phases, ctrls, anchor_rows = [], [], [], [], [], []
raw_rows = 0
for f in recordings:
    trial = "optical_chopper_data_" + f.lower()
    raw = rows(dec / trial / "results.csv")
    raw_rows += len(raw)
    groups = defaultdict(list)
    windows = defaultdict(dict)
    seen = set()
    for r in raw:
        m, model, t = r["metric"], r["simulator"], int(r["turn"])
        index, start = int(r["window_index"]), int(r["real_start_us"])
        k = t, index
        confirm(start == int(r["simulated_start_us"]) and r["trial"] == trial, (f, k))
        confirm((k, m, model) not in seen, "Duplicate result")
        seen.add((k, m, model))
        for label, val in [("start", start), ("real", int(r["n_events_real"])),
                           (model, int(r["n_events_simulated"]))]:
            confirm(windows[k].setdefault(label, val) == val, (f, k, label))
        groups[m, model, t].append(avg_input(m, r))
    n = int(summary[f, metrics[0]]["turns"])
    confirm(len(raw) == n*40*10 and len(windows) == n*40 and
            len(set(v["start"] for v in windows.values())) == n*40, f)
    period = periods[f]
    starts = sorted(v["start"] for v in windows.values())
    gaps = [b-a for a, b in zip(starts, starts[1:]) if b-a < 5000]
    row = dict(recording=f, rotation_period_us=period, degrees_per_frame_at_30fps=12e6/period,
               turns=n, sampled_windows_per_sim=len(windows), real_adjacent_pairs=n-1,
               real_adjacent_window_comparisons=floor[f, "swd"]["n_valid"],
               overlapping_boundaries=len(gaps), largest_overlap_us=5000-min(gaps) if gaps else 0)
    for name in ["real", *models]:
        rate = rates[f, name]
        whole = int(rate["events"]) / float(rate["duration_s"])
        same(whole, rate["total_event_rate_hz"], (f, name))
        row[name+"_masked_events_per_second"] = whole
        row[name+"_mean_events_per_sampled_window"] = fmean(w[name] for w in windows.values())
        if name != "real":
            row[name+"_whole_rate_over_real"] = whole/row["real_masked_events_per_second"]
            row[name+"_sampled_count_over_real"] = (row[name+"_mean_events_per_sampled_window"] /
                                                    row["real_mean_events_per_sampled_window"])
            same(row[name+"_whole_rate_over_real"], rate["total_rate_relative_to_real"], f)
    coverage.append(row)
    curves = {}
    for m in metrics:
        reported = summary[f, m]
        p = sorted(pairs[f, m], key=lambda r: int(r["period_index"]))
        confirm(len(p) == n-1 == int(reported["pairs"]) and int(reported["turns"]) == n, (f, m))
        confirm([int(r["period_index"]) for r in p] == list(range(n-1)), (f, "pairs"))
        confirm(all(int(r["n_valid"]) == int(r["n_comparisons"]) == period//5000 for r in p), (f,m))
        pair_means = [avg_input(m, r, "mean_") for r in p]
        unrooted = {"adjacent": fmean(pair_means)}
        same(unrooted["adjacent"], avg_input(m, floor[f,m], "mean_"), (f,m,"ref"))
        per = {"adjacent": [dist(m, v) for v in pair_means]}
        for s in models:
            vals = [groups[m,s,t] for t in range(n)]
            confirm(all(len(v)==40 for v in vals), (f,m,s))
            per[s] = [dist(m, fmean(v)) for v in vals]
            for t, value in enumerate(per[s]):
                same(value, turns[f,m,s,t]["turn_distance"], (f,m,s,t))
            unrooted[s] = fmean(v for turn in vals for v in turn)
        row = dict(recording=f, metric=m, turns=n, adjacent_pairs=n-1)
        for s, label in zip(sources, ["N", "v2e_D", "v2ce_D"]):
            row[s] = dist(m, unrooted[s])
            same(row[s], reported[label], (f,m,s))
            row[s+"_mean_signed_sq"] = unrooted[s] if m.startswith("mmd") else ""
            row[s+"_min"] = min(per[s])
            row[s+"_max"] = max(per[s])
            row[s+"_sd"] = stdev(per[s])
            same(row[s+"_sd"], reported["N_sd_over_pairs" if s=="adjacent" else s+"_sd_over_turns"], "SD")
        diffs = [b-a for a,b in zip(per["v2e"], per["v2ce"])]
        row["turns_v2e_lower"] = sum(v>0 for v in diffs)
        row["turns_v2ce_lower"] = sum(v<0 for v in diffs)
        row["turns_tied"] = sum(v==0 for v in diffs)
        row["v2ce_minus_v2e"] = row["v2ce"] - row["v2e"]
        for t,d in enumerate(diffs):
            byturn.append(dict(recording=f, metric=m, turn_zero_based=t, v2e=per["v2e"][t],
                               v2ce=per["v2ce"][t], v2ce_minus_v2e=d))
        scores.append(row)
        if m not in ("swd","mmd_rbf75"):
            continue
        src = matched if m.startswith("mmd") else temporal
        curve = sorted((float(r["magnitude"]), dist(m,avg_input(m,r,"mean_")))
                       for r in rows(src / trial / "temporal_offset/summary.csv")
                       if r["metric"]==m and 0<=float(r["magnitude"])<=45)
        confirm(all(b[1]>a[1] for a,b in zip(curve,curve[1:])), (f,m,"phase curve"))
        curves[m] = dict(curve)
        for x in (r for r in cross if r["recording"]==f.lower() and r["metric"]==m):
            same(x["distance"], curves[m][float(x["rotation_deg"])], "direct anchor")
            if float(x["rotation_deg"])==5:
                confirm(x["shift_px_per_axis_beyond_range"]==x["noise_pct_beyond_range"]=="False", x)
                anchor_rows.append(dict(recording=f,metric=m,angle_deg=5,distance=x["distance"],
                                        translation_px_per_axis=x["shift_px_per_axis"],
                                        added_events_percent_of_original=x["noise_pct"]))
        for s in sources:
            key = "floor_whole_recording" if s=="adjacent" else s
            c = conversions[f,m,key]
            same(c["mean_distance"], row[s], "conversion input")
            a,b,u,v,ang = interpolate(curve,row[s])
            confirm(c["rotation_deg_beyond_range"]=="False", c)
            same(ang, c["rotation_deg"], "interpolated phase")
            phases.append(dict(recording=f, metric=m, source=s, distance=row[s],
                               low_deg=a,high_deg=b,low_score=u,high_score=v,
                               equivalent_deg=ang,score_at_10deg=curves[m][10],
                               difference_from_10deg=row[s]-curves[m][10]))
for f in ("F1","F5"):
    for what in ("floor","grid","count","grid+count","v2ce"):
        data = [x for x in controls if x["recording"]==f.lower() and x["comparison"]==what]
        confirm(len({x["window_start_us"] for x in data}) == len(data) == 40, (f,what))
        ctrls.append(dict(recording=f, condition=what, windows=len(data),
                          median_swd=median(float(x["swd"]) for x in data)))
# The archive is only for attributing the change to pairing versus turn coverage.
old = rows(dec / "old_and_new_pairing.csv")
pairing = []
for f in recordings:
    for model in models:
        cur = [v for v in old if v["speed"]==f and v["simulator"]==model]
        confirm(len(cur)==3 and {int(v["turn"]) for v in cur}=={0,1,2}, (f,model))
        for r in cur:
            same(r["new"], turns[f, "mmd_rbf75", model, int(r["turn"])]["turn_distance"], "three-turn check")
        # All three per-turn estimates are positive, so squaring recovers their means.
        confirm(all(float(v[col])>0 for v in cur for col in ("old","new")), "signed means needed")
        pairing.append(dict(recording=f, simulator=model,
                            previous_three_turns=math.sqrt(fmean(float(v["old"])**2 for v in cur)),
                            corrected_three_turns=math.sqrt(fmean(float(v["new"])**2 for v in cur)),
                            corrected_all_turns=summary[f,"mmd_rbf75"][model+"_D"]))
save("pairing_audit_mmd75",pairing)
save("distances", scores)
save("simulators_by_turn", byturn)
save("coverage_and_rates", coverage)
save("phase_equivalents", phases)
save("five_degree_crosswalk", anchor_rows)
save("v2ce_controls", ctrls)
save("sources", [dict(path=k,sha256=v) for k,v in sorted(files.items())])
print(f"Checked {raw_rows:,} score rows, {len(turns)} turn scores, {len(scores)*3} recording aggregates and {len(phases)} phase lookups.")
if not args.no_figures:
    from figures import render
    render(out, scores, phases)
