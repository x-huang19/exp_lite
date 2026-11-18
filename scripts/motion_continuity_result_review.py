"""Summarize fixed evaluation records without running the detector again."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.motion_calibrated_train import sha, write


def read(path):
    return json.loads(path.read_text())


def mechanism_stats(records):
    rows = [lag for case in records for lag in case["reading"]]
    same_mass = []
    strong_mass = []
    for row in rows:
        for key, values in (("same_offset", same_mass), ("neighbor_offset", strong_mass)):
            if row[key] in row["candidates"]:
                values.append(row["weights"][row["candidates"].index(row[key])])
    return dict(scenes=len(records), tap_count=len(rows), same_covered=sum(r["same_covered"] for r in rows),
                zero_covers_same=sum(r["zero_covers_same"] for r in rows),
                only_nonzero_same_covered=sum(r["same_covered"] and not r["zero_covers_same"] for r in rows),
                same_neighbor_overlap=sum(r["overlap_geometry"] for r in rows),
                mean_same_cell_weight_given_covered=float(np.mean(same_mass)) if same_mass else None,
                mean_neighbor_cell_weight_given_covered=float(np.mean(strong_mass)) if strong_mass else None,
                zero_offset_weight_median=float(np.median(
                    [r["weights"][r["candidates"].index(0)] for r in rows])))


def display_examples(arms):
    ids = [k[0] for k in arms["B"] if k[1]=="near"]
    attrib = lambda a,k,c: arms[a][k,c]["attributable_weak_hits"]/arms[a][k,c]["weak_frames"]
    patterns = {
        "both_near_lower_than_isolated": min(ids,key=lambda k: (
            sum(attrib(a,k,"near")-attrib(a,k,"isolated") for a in ("B","C")), k)),
        "largest_C_minus_B_near": max(ids,key=lambda k: (attrib("C",k,"near")-attrib("B",k,"near"),k)),
        "largest_B_minus_C_near": max(ids,key=lambda k: (attrib("B",k,"near")-attrib("C",k,"near"),k)),
    }
    keys = ("weak_frames", "weak_hits", "attributable_weak_hits", "weak_hidden_despite_strong_frames",
            "weak_neighbor_conflicts", "strong_repeated_while_weak_frames", "snr_band", "gap_band",
            "target_neighbor_delta_db", "movement")
    return {name:dict(scene=scene, arms={a:{c:{k:arms[a][scene,c][k] for k in keys}
                     for c in ("isolated","near","far")} for a in ("B","C")})
            for name,scene in patterns.items()}


def plot_near(groups, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    specs = [("near","All near"),("near/gap_band/0","Gap 3.5–4.5 Hz"),("near/gap_band/1","Gap 4.5–6 Hz"),
             ("near/target_neighbor_delta_db/12","Contrast 12 dB"),("near/target_neighbor_delta_db/18","Contrast 18 dB"),
             ("near/snr_band/0","SNR −3–0 dB"),("near/snr_band/1","SNR 0–3 dB"),("near/snr_band/2","SNR 3–6 dB"),
             ("near/movement/stable","Stable"),("near/movement/small","Small drift"),("near/movement/more_motion","More motion")]
    fig,ax=plt.subplots(figsize=(9,5.2))
    ax.axvline(0,color=".45",ls="--",lw=1)
    for key,color,shift,label in (("weak_recall","#0072BD",-.11,"Weak recall"),
                                  ("attributable_recall","#D95319",.11,"Attributable weak recall")):
        rows=[groups[name][key] for name,_ in specs]
        loc=np.array([x["delta"] for x in rows])*100
        ci=np.array([x["ci"] for x in rows]).T*100
        ax.errorbar(loc,np.arange(len(rows))+shift,xerr=np.maximum(0,np.stack((loc-ci[0],ci[1]-loc))),fmt="o",ms=4,color=color,capsize=2,label=label)
    ax.set_yticks(range(len(specs)))
    ax.set_yticklabels([f"{label}  (n={groups[k]['weak_recall']['n']})" for k,label in specs])
    ax.invert_yaxis()
    ax.set_xlabel("Dynamic C minus fixed-frequency B (percentage points)")
    ax.set_title("Weak-line detection near a strong line")
    ax.grid(axis="x",alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"near_strata.png",dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("evaluation",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    folder=args.evaluation
    summary=read(folder/"paired_summary.json")
    arms={}
    pooled={}
    diagnostics={}
    for arm in ("B","C"):
        path=folder/f"{arm}_per_master.json"
        identity=read(folder/f"{arm}_input_identity.json")
        assert identity["results_sha256"]==sha(path) and identity["input_sha256"]==summary["input_sha256"]
        records=read(path)
        arms[arm]={(r["master_scene_id"],r["condition"]):r for r in records}
        assert len(arms[arm])==len(records)==2172
        pooled[arm]={}
        for condition,n in Counter(r["condition"] for r in records).items():
            group=[r for r in records if r["condition"]==condition]
            pooled[arm][condition]=dict(mothers=n, false_pixels=sum(r["false_pixels"] for r in group),
                negative_pixels=sum(r["negative_pixels"] for r in group),weak_frames=sum(r.get("weak_frames",0) for r in group),
                weak_hits=sum(r.get("weak_hits",0) for r in group),
                h0_alarms=sum(r["background_alarm"] for r in group) if condition=="H0" else None)
        diagnostics[arm]=mechanism_stats(read(folder/f"{arm}_mechanism.json"))
    write(args.output/"review.json",dict(pooled=pooled,mechanism=diagnostics,examples=display_examples(arms),
          summary_sha256=sha(folder/"paired_summary.json"), note="Examples selected after scoring, descriptive only"))
    with (args.output/"strata.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("group","metric","n","B_or_first","C_or_second","delta","ci95_low","ci95_high"))
        for group, table in sorted(summary["groups"].items()):
            for metric,r in sorted(table.items()):
                writer.writerow((group,metric,r["n"],r["left"],r["right"],r["delta"],*r["ci"]))
    plot_near(summary["groups"],args.output)


if __name__=="__main__":
    main()
