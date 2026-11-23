"""Collect published aggregate results with the SHA-256 of each original experiment record."""
import hashlib
import json
import sys
from pathlib import Path


def select(record, *fields):
    return {field: record[field] for field in fields}


def collect(archive):
    sources = {}

    def load(key, path):
        raw = (archive / path).read_bytes()
        sources[key] = {"path": path, "sha256": hashlib.sha256(raw).hexdigest()}
        return json.loads(raw)

    main = load("baselines", "dense-fldnet-budget-switch-validation-20261123a/main-table.json")
    switch = load("switch", "dense-fldnet-budget-switch-validation-20261123a/supplement-result.json")
    center = load("dense_c", "dense-localizable-center-control-20261123a/validation/result.json")
    four = load("candidate_query4", "dense-track-query-20261123a/validation/result.json")
    segments = load("tracklets", "tracklet-assoc-formal-20261123a/eval/comparison.json")
    direct = {}
    for key, run in (("query9", "direct-line-query-20261123a"),
                     ("query32", "direct-line-query-32-20261123a")):
        result = load(key, run + "/validation/result.json")
        direct[key] = select(result, "b", "head", "readout_sha256", "budget", "threshold",
                             "detector_pass", "false_tracks_within_budget", "gates")
        direct[key]["lost_by_group"] = {k:len(v) for k,v in result["lost"].items()}
        direct[key]["new_by_group"] = {k:len(v) for k,v in result["new"].items()}
    folder = "direct-line-query-32-20261123a/validation/"
    fitting = load("query32_fit", folder + "training.json")
    activation = load("query32_activation", folder + "validation-activation.json")
    return {
        "sources": sources,
        "baselines": main,
        "switch": switch,
        "dense_c": select(center, "baseline", "revised", "gates", "passed", "checkpoint", "identity"),
        "candidate_query4": select(four, "a", "b", "gates", "passed", "head"),
        "tracklets": select(segments, "gap", "query", "gates", "passed", "points_checked", "head_sha256"),
        **direct,
        "query32_fit": select(fitting, "identity", "stream", "manifests", "updates", "views",
                              "trainable_parameters", "elapsed_s", "last100_losses", "counts",
                              "frozen_features_bitwise_equal"),
        "query32_activation": {
            "protected_frame_stages": activation["protected_frame_stages"],
            "real": {k:dict(mothers=v["mothers"], frames=v["frames"],
                            all_32_reported_frames=v["points_per_frame"][32])
                     for k,v in activation["real"].items()},
        },
    }


if __name__ == "__main__":
    print(json.dumps(collect(Path(sys.argv[1])), ensure_ascii=False, indent=2, sort_keys=True))
