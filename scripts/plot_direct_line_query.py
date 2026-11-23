"""Plot the saved validation readouts with full-band and local panels."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

from scripts import dense_track_query_baseline as baseline
from scripts.single_band_paper_evaluate import read
from src.model.direct_line_query import LOCATABLE


def cases(result, events):
    used = set()
    for field, prefix in (("lost", "Lost reference hit"), ("new", "New weak-line hit")):
        for group in ("near_synthetic", "near_real", "isolated"):
            if field == "new" and group == "isolated":
                continue
            if field == "new" and prefix is None:
                break
            for key, time, _ in result[field][group]:
                if key not in used:
                    used.add(key)
                    yield key, time, prefix
                    if field == "new":
                        prefix = None
                    break
    for event in events:
        if (event["key"] not in used and event["a"]["outcome"]=="correct"
                and event["b"]["outcome"] in ("wrong_neighbor","lost","abstain")):
            yield event["key"],event["a"]["after"][0],"Recovery disagreement"
            return


def plot(root, data, job, tracker):
    split=data/"data/validation"
    records=read(split/"manifest.json")
    index={r["key"]:i for i,r in enumerate(records)}
    result=read(root/"result.json")
    events=read(root/"recovery-identity.json")
    event_lookup={row["key"]:row for row in events}
    lock=read(tracker)
    previous=np.load(job/"candidates/validation/dense+h/predictions.npy",mmap_mode="r",allow_pickle=False)
    with np.load(root/"readout.npz",allow_pickle=False) as z:
        hz,prob,state=[z[k] for k in ("hz","prob","state")]
    out=root/"figures"
    out.mkdir()
    cmap=LinearSegmentedColormap.from_list("blue_green",["#352a87","#2845bf","#1365c0","#057fae",
                                  "#079a9b","#43b77a","#a9bd59","#edb945","#f8fa16"],N=256)
    time=np.arange(256)+.5
    displays=list(cases(result,events))
    if not displays:
        row=next(row for row in events if row["a"]["outcome"]=="correct")
        displays=[(row["key"],row["a"]["after"][0],"Recovery example")]
    with PdfPages(out/"direct-query-cases.pdf") as book:
        for key,t,note in displays:
            i=index[key]
            row=records[i]
            file=split/row["views"][0]["file"]
            mix,truth,valid,active=baseline.frame.load_arrays(file,("mixture","f_hz","position_valid","activity"))
            assert mix.shape==(1,256,256)
            db=20*np.log10(np.maximum(mix[0],1e-10))
            db-=db.max()
            low,high=np.percentile(db,[1,99.85])
            a,_=baseline.readout_a(*previous[i],lock["config"])
            b=np.where((state[i]==LOCATABLE)&(prob[i]>result["threshold"]),hz[i],np.nan)
            ev=event_lookup.get(key)
            row_ids=[ev[n]["prediction_row"] if ev else None for n in ("a","b")]
            t0,t1=max(0,t-12),min(256,t+13)
            if note=="Recovery disagreement" and ev is not None:
                t0,t1=max(0,ev["a"]["before"][0]-4),min(256,ev["a"]["after"][-1]+5)
            f0=max(29.5,float(truth[0,t0:t1].min())-5)
            f1=min(285.5,float(truth[0,t0:t1].max())+5)
            fig,axes=plt.subplots(2,3,figsize=(11.8,7.6),constrained_layout=True)
            fig.suptitle(f"{key}  |  {note}  |  frame {t}")
            for col,(title,traces,highlight) in enumerate(zip(
                    ("Input and reference","Dense f+H with gap linking","Direct line query"),
                    (None,a,b),(None,*row_ids))):
                for z in range(2):
                    ax=axes[z,col]
                    img=ax.imshow(db,extent=(29.5,285.5,0,256),origin="lower",aspect="auto",
                                  interpolation="nearest",cmap=cmap,vmin=low,vmax=high,rasterized=True)
                    if traces is None:
                        for source,annotation in enumerate(np.where(valid&active,truth,np.nan)):
                            ax.plot(annotation,time,"--" if source==0 else ":",color="white",
                                    lw=1.1,marker=".",ms=3 if z else 1.5)
                    else:
                        rows,ts=np.nonzero(np.isfinite(traces))
                        ax.scatter(traces[rows,ts],time[ts],s=8 if z else 1.5,color="white",linewidths=0)
                        if highlight is not None:
                            ax.plot(traces[highlight],time,color="#fb4398",lw=1.,marker=".",ms=4)
                    if z:
                        ax.set(xlim=(f0,f1),ylim=(t0,t1),xlabel="Frequency (Hz)")
                    else:
                        ax.add_patch(Rectangle((f0,t0),f1-f0,t1-t0,fill=False,color="#ffb1d9",lw=1.2))
                        ax.set(title=title,xlim=(29.5,285.5),ylim=(0,256))
                    if col==0:
                        ax.set_ylabel("Time (s)")
            fig.colorbar(img,ax=axes,orientation="horizontal",shrink=.56,label="Relative spectrum level (dB)")
            fig.supxlabel("Left: locatable truth. Middle and right: reported centers. "
                         "Pink box: zoom. Magenta track: pre-valley ID.")
            fig.savefig(out/(key+".png"),dpi=140)
            book.savefig(fig,dpi=140)
            plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("root","data","job","tracker"):
        parser.add_argument("--"+field,type=Path,required=True)
    args=parser.parse_args()
    plot(args.root,args.data,args.job,args.tracker)
