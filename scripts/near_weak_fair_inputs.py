"""Lock the existing A weight chain and common input schedule for the fair baselines."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_single_band_scale_development import publish, sha
from scripts.single_band_scale_train import BATCH, SEED, prefix_stream, schedule


VERSION = "near-weak-fair-baselines-v1"
PREFIX = "d79463aa440e884b7c5ca36e91cdb69630976798c18a5ea1cc068d5fbf4bcac4"
TRAIN = "bd14bbf072fbda4d7d93d82a5f9c894b2a00dea65937b2d94c1f19a586879670"
WIDE = "ee57385936eded7b5c0546403676a1434f6129bf40cb80782e20d6066623dc2f"
VALIDATION = "8a8d3aeff6b39e18c75ce7428a8f99e04bc875659c493b9dd8c4911afc0570c3"
PRIMARY = "83b36b12524165a68cc8270288ca88668dfc8a76fa0bc607030af7bbe2feb4c9"
INDEX_ORDER = "384d65e480ca6d271e6cbffce4b905f9e3468c7cfa624d50210fae799a88d083"
PROTOCOL = "dba9ee823e53a083e8431478b4008b9481427907405a3f0924f843207d3ae263"
CAP = 28002
A_CUT = 0.2278100550174713
INITIAL_UPDATES, PHASE_UPDATES, PHASES = 2400, 10176, 5
TOTAL_UPDATES = INITIAL_UPDATES + PHASE_UPDATES * PHASES
ARMS = ("fldnet", "mdl")
START_HEADS = {
    "fldnet": "f23ed64ac84ebd9948f8f65cb539d63b50676655799df6a7e7c950f119111a05",
    "mdl": "9b098c76841b844aecbc42d04ce07f1ce21c34944be7223ac56736e1bb757068",
}


def read(path):
    return json.loads(path.read_text())


def digest_array(a):
    return sha256(np.asarray(a, dtype="<i4").tobytes()).hexdigest()


def row_bytes(key, view):
    return (json.dumps([key, view["kind"], view["sha256"]], separators=(",", ":")) + "\n").encode()


def formal(node):
    return node / "weak-line-data-scale-formal-20261120a"


def original_protocol(node):
    return node / "direct-line-query-ranking-20261123a/protocol.json"


def original_arm(node, arm):
    name = ("weak-line-paper-fldnet-20261121a" if arm == "fldnet"
            else "weak-line-paper-mdl-full-20261121a")
    return node / name / "arm"


def a_arm(node):
    return node / "direct-line-query-owner-20261124a/A"


def switch_root(node):
    return node / "dense-fldnet-budget-switch-validation-20261123a"


def holdout_root(node):
    return node / "single-band-joint-crowding-20261125a"


def phase_order(protocol, phase):
    if not 1 <= phase <= PHASES:
        raise ValueError("expected one of five continuation phases")
    return [(i, j if phase > 1 else -1) for i, j in protocol["order"]]


def reference_batches(order):
    for start in range(0, len(order), BATCH):
        rows = order[start:start+BATCH]
        if len(rows) != BATCH:
            raise ValueError("partial primary batch in the locked order")
        yield [i for i, _ in rows] + [j for _, j in rows if j >= 0]


def training_order(node, archive):
    root = formal(node) / "data"
    main, wide, val = root/"train", node/"direct-line-query-20261123a/wide/train", root/"validation"
    reads = {d: read(d/"manifest.json") for d in (main, wide, val)}
    assert [sha(d/"manifest.json") for d in (main, wide, val)] == [TRAIN, WIDE, VALIDATION]
    assert [len(reads[d]) for d in (main, wide, val)] == [9600, 576, 4640]
    assert Counter(r["background"] for r in reads[main]) == {"synthetic":7200, "real":2400}
    keys = {d: {r["key"] for r in rows} for d, rows in reads.items()}
    assert keys[main].isdisjoint(keys[wide]) and keys[val].isdisjoint(keys[main] | keys[wide])
    recordings = [{r["recording"]["encounter"] for r in reads[d] if r["recording"]} for d in (main, val)]
    assert recordings[0].isdisjoint(recordings[1])
    options = {str(d): {r["key"]: {v["kind"]: v for v in r["views"]} for r in reads[d]}
               for d in (main, wide)}
    path = original_protocol(node)
    assert sha(path)==PROTOCOL==sha(archive/"direct-line-query-ranking-20261123a/validation/protocol.json")
    data = read(path)
    assert data["validation"]==VALIDATION and data["manifests"]==[TRAIN,WIDE]
    assert len(data["unique"])==17932 and len(data["order"])==81408
    for r in data["unique"]:
        assert options[r["directory"]][r["key"]][r["view"]["kind"]]==r["view"]
    active, auxiliary = zip(*data["order"])
    primary = sha256()
    for i, j in data["order"]:
        a = data["unique"][i]
        primary.update(row_bytes(a["key"],a["view"]))
        if j>=0:
            b = data["unique"][j]
            assert a["key"]==b["key"] and a["view"]["kind"]=="reference" and b["view"]["kind"]=="off"
    assert primary.hexdigest()==data["primary_stream"]==PRIMARY
    assert digest_array(data["order"])==INDEX_ORDER
    assert len(set(j for j in auxiliary if j>=0))==94 and sum(j>=0 for j in auxiliary)==376
    for batch in np.split(np.asarray(active),8):
        assert len({data["unique"][i]["key"] for i in batch})==10176
    short = schedule(reads[main])
    assert prefix_stream(reads[main],short,INITIAL_UPDATES)==PREFIX
    sw = read(switch_root(node)/"supplement-manifest.json")["rows"]
    held = read(holdout_root(node)/"manifest.json")["rows"]
    far = read(node/"direct-line-query-far960-20261125a/replacement-plan.json")["swaps"]
    absent = {r["key"] for r in sw+held} | {r["new"]["key"] for r in far}
    assert absent.isdisjoint(keys[main] | keys[wide])
    return data, reads[val], {str(d):sha(d/"manifest.json") for d in reads}


def self_state(path, expected):
    checksum = path.with_suffix(".pt.sha256")
    assert sha(path)==expected==checksum.read_text().strip()
    return torch.load(path, map_location="cpu")


def training_receipts(node, archive, protocol):
    table = {}
    for arm in ARMS:
        path = original_arm(node,arm)
        digest = START_HEADS[arm]
        c = self_state(path/"step-2400.pt",digest)
        receipt = read(path/"training.json")
        assert sha(archive/path.parent.name/"step-2400.pt")==digest
        assert c["identity"]==receipt["identity"] and receipt["updates"]==c["update"]==2400
        assert receipt["stream"]==c["stream"]==PREFIX and c["identity"]["seed"]==SEED
        assert c["identity"]["batch"]==BATCH and c["identity"]["train"]==TRAIN
        assert c["identity"]["validation"]==VALIDATION
        table[arm] = dict(weights=digest,path=str(path/"step-2400.pt"),updates=2400,views=19200,order=PREFIX,
                          identity=c["identity"],training=sha(path/"training.json"))
    files = (
        ("dense+h","single-band-dense-hann-20261122a","arms/dense+h","step-2400.pt",
         "dc6884e4d1c8240699177a392ef2d52df4194334cfa1c104ea7bc8e395c601a9","spectrum encoder, decoder and dense centre/Hann head"),
        ("B","direct-line-query-switch-20261123a","","step-10176.pt",
         "99e42d21273d1b3782dcad71126b56e8ce9424c97bdfc6bf250695591ea7b363","32-query head, frozen dense backbone"),
        ("ranking","direct-line-query-ranking-20261123a","ranking","step-10176.pt",
         "d9476ed108ebd60990a3ac1da44a580f18eed313c153523e4cdd1e6828bf5c76","report point/ranking head, frozen geometry"),
        ("frame","direct-line-query-context-20261124a","frame","step-10176.pt",
         "2207237e1bc86c7d8c465e66b9283b43443b8b48ecf46671995fc03ea21b55fe","same-frame report residual, frozen geometry and base score"),
        ("exactly_one","direct-line-query-exactly-one-20261124a","exactly_one","step-10176.pt",
         "f5749cb4dea5dceb1e64a2f751639a34b9f06de3b133db66bbade49511d7564c","report residual and zero-initialized spectral projection"),
        ("A","direct-line-query-owner-20261124a","A","step-10176.pt",
         "9d49947a3fcd93f6f2e3bc8199dbc61e17d2e7f5311335034d8d657001df36ff","live 32-query head, centre refinement and report residual"),
    )
    chain = []
    initial = None
    for i,(name, parent, subdir, weight, expected, trained) in enumerate(files):
        r = node/parent
        c = self_state(r/subdir/weight,expected)
        state = c["identity"]
        steps, order, attached = (2400,PREFIX,0) if i==0 else (10176,PRIMARY if i==1 else INDEX_ORDER,376 if i>=2 else 0)
        assert c["update"]==steps and c["stream"]==order
        if i in (1,2):
            assert state["base"]==initial
        if i>2:
            assert state["start"]==initial
        if i>=2:
            assert state["protocol"]==PROTOCOL
        receipt = read((r/subdir if i in (0,5) else r)/"training.json")
        assert receipt["identity"]==state and receipt["updates"]==steps
        assert receipt.get("actual_order", receipt.get("stream"))==order
        if i>=2:
            assert (receipt["main_views"],receipt["auxiliary_views"])==(81408,376)
        if i==0:
            assert expected==protocol["shared_base"] and state["train"]==TRAIN and state["validation"]==VALIDATION
        chain.append(dict(stage=name,trained=trained,start=initial,head=expected,receipt=sha(
            (r/subdir if i in (0,5) else r)/"training.json"),steps=steps,primary=steps*BATCH,auxiliary=attached,
            source=str(r/subdir/weight),order=order,
            optimizer_parameters=sum(v["exp_avg"].numel() for v in c["optimizer"]["state"].values() if "exp_avg" in v)))
        initial = expected
    a = read(a_arm(node)/"result.json")
    assert a["head"]==chain[-1]["head"] and a["threshold"]==A_CUT
    assert a["b"]["scores"]["overall"]["fp"]==27801
    for name in ("result.json","readout.json","training.json"):
        assert sha(a_arm(node)/name)==sha(archive/"direct-line-query-owner-20261124a/validation/A"/name)
    assert sha(a_arm(node)/"readout.npz")==a["readout_sha256"]
    return table, chain


def lock(node, archive, out):
    protocol, val, manifests = training_order(node,archive)
    starts, chain = training_receipts(node,archive,protocol)
    scorer = archive/"direct-line-query-far960-20261125a/preparation/round7_single_band_frame_detection.py"
    assert sha(scorer)==read(node/"dense-track-query-20261123a/a-lock.json")["identity"]["score_source"]
    points = [[r["key"], t, r["background"], (r["recording"] or {}).get("path")]
              for r in val if r["request"]["group"]=="natural" for t in r["event"].get("visible",[])]
    assert Counter(r[2] for r in points)=={"synthetic":84,"real":140}
    assert len({r[0] for r in points if r[2]=="synthetic"})==71
    assert len({r[0] for r in points if r[2]=="real"})==102 and len({r[3] for r in points if r[2]=="real"})==21
    totals = {k:sum(r[k] for r in chain) for k in ("steps","primary","auxiliary")}
    assert totals=={"steps":53280,"primary":426240,"auxiliary":1504}
    publish(out/"input-lock.json",dict(version=VERSION,manifests=manifests,seed=SEED,batch=BATCH,
             controls=starts,chain=chain,totals=totals,continuation_steps=50880,protocol=PROTOCOL,
             score_source=str(scorer),score_sha256=sha(scorer),validation_mask=VALIDATION,cap=CAP,
             A_readout=read(a_arm(node)/"readout.json")["sha256"],main_points=points))
    print("frozen prefix and inherited weight chain",totals,"validation points",len(points),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("node","archive","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    lock(args.node,args.archive,args.out)


if __name__=="__main__":
    main()
