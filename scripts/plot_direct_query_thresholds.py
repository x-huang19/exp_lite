"""Render the measured false-points/recall trade-off from the threshold audit JSON."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


def main(data_file, font_file):
    with open(data_file, encoding="utf-8") as stream:
        data = json.load(stream)
    font = FontProperties(fname=font_file)
    rows = data["diagnostic_rows"]
    frames = data["known_frames"]
    truths = data["truth_points"]
    blue, green = "#0072BD", "#12815E"
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                         "font.family":"DejaVu Sans","font.size":10,"axes.linewidth":.8})
    fig, ax = plt.subplots(figsize=(9.3,4.95))
    fig.subplots_adjust(left=.095,right=.962,top=.80,bottom=.16)
    fig.text(.095,.931,"降低报点阈值，要增加多少虚警？",fontproperties=font,
             fontsize=18,color="#10394b")
    fig.text(.095,.867,"32 queries   ·   552,960 validation frames   ·   235,004 true points   ·   ±0.75 Hz",
             fontsize=10.5,color="#476271")
    x = [1000*pt["fp"]/frames for pt in data["curve"]]
    y = [100*pt["tp"]/truths for pt in data["curve"]]
    ax.set_xscale("log")
    ax.set(xlim=(41,35500),ylim=(54,101.9))
    ax.xaxis.set_major_locator(FixedLocator([50,100,300,1000,3000,10000,25000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([60,70,80,90,100])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.0f}%"))
    ax.grid(axis="y",color="#dde6e9",linewidth=.8)
    ax.grid(axis="x",color="#edf1f3",linewidth=.65)
    ax.set_axisbelow(True)
    ax.set_xlabel("每千帧虚警点数（对数刻度）",fontproperties=font,fontsize=11,labelpad=9)
    ax.set_ylabel("总体命中率",fontproperties=font,fontsize=11,labelpad=9)
    for sp in ("left","bottom"):
        ax.spines[sp].set_color("#9aadb4")
    ax.tick_params(colors="#415663")
    base = rows["frozen"]
    fld = data["original_reference"]["fldnet"]
    fld_case = rows["fldnet_tp"]
    ax.hlines(fld["recall"]*100, fld["fp_per_1000"], fld_case["false_per_1000"],
              color=green,linestyle=(0,(4,3)),linewidth=1.2)
    ax.plot(x,y,color=blue,linewidth=2.2,zorder=3)
    points = [
        (base, "原预算", (9,1), "left"),
        (rows["threshold_0.70"],"τ = 0.70",(8,-8),"left"),
        (rows["half_of_score_blocked"],"追回一半门限漏点",(10,-7),"left"),
        (fld_case,"追平基线的命中数",(10,-19),"left"),
        (rows["all_recoverable_min_fp"],"追回全部门限漏点",(-7,-19),"right")]
    for m,label,offset,align in points:
        p=(m["false_per_1000"],100*m["recall"])
        ax.scatter(*p,s=41,color=blue,edgecolors="white",linewidths=1.05,zorder=4)
        ax.annotate(label,p,xytext=offset,textcoords="offset points",ha=align,va="center",
                    fontproperties=None if "0.70" in label else font,fontsize=9.5,color="#08547a",zorder=5)
    p=(fld["fp_per_1000"],100*fld["recall"])
    ax.scatter(*p,s=57,marker="D",color=green,edgecolors="white",linewidths=1,zorder=4)
    ax.annotate("FLDNet",p,xytext=(8,8),textcoords="offset points",color=green,fontsize=9.5)
    fig.savefig(sys.stdout.buffer,format="png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
