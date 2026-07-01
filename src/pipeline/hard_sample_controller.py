from copy import deepcopy
from typing import Dict


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _safe_set(obj, path, value):
    parts = path.split(".")
    cur = obj
    for part in parts[:-1]:
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
        if cur is None:
            return False
    leaf = parts[-1]
    try:
        if isinstance(cur, dict):
            if leaf in cur:
                cur[leaf] = value
                return True
            return False
        if hasattr(cur, leaf):
            setattr(cur, leaf, value)
            return True
    except Exception:
        return False
    return False


class PhysicsHardSampleController:
    def __init__(self, cfg):
        self.cfg = cfg or {}
        self.mode = str(_cfg_get(cfg, "mode", "off")).lower()
        self.eta = float(_cfg_get(cfg, "eta", 0.05))
        self.bounds = deepcopy(_cfg_get(cfg, "p_bounds", {}))
        self.probs = deepcopy(_cfg_get(cfg, "default_probs", {}))
        self.stage_idx = 0

    @property
    def enabled(self) -> bool:
        return bool(_cfg_get(self.cfg, "enable", False)) and self.mode != "off"

    def _clip(self, key, value):
        lo, hi = self.bounds.get(key, [0.0, 1.0])
        return max(float(lo), min(float(hi), float(value)))

    def update(self, metrics: Dict[str, float]):
        if not self.enabled:
            return self.probs
        metrics = metrics or {}
        if self.mode == "error_feedback" and metrics:
            mapping = {
                "fragmentation_error": "intermittency",
                "frequency_offset_error": "freq_shift",
                "false_cluster_error": "cluster",
                "weak_line_miss_error": "low_snr_sampling",
                "overall_miss_rate": "time_masking",
            }
            for metric_name, prob_name in mapping.items():
                if metric_name in metrics and prob_name in self.probs:
                    self.probs[prob_name] = self._clip(prob_name, self.probs[prob_name] + self.eta * float(metrics[metric_name]))
        else:
            progress = min(1.0, (self.stage_idx + 1) / 8.0)
            for key in list(self.probs.keys()):
                lo, hi = self.bounds.get(key, [self.probs[key], self.probs[key]])
                target = float(lo) + (float(hi) - float(lo)) * progress
                self.probs[key] = self._clip(key, target)
        self.stage_idx += 1
        return self.probs

    def apply_to_cfg(self, cfg):
        if not self.enabled:
            return cfg
        dataset = _cfg_get(_cfg_get(cfg, "data", None), "dataset", None)
        pipeline = _cfg_get(_cfg_get(cfg, "data", None), "pipeline", None)
        if dataset is None:
            return cfg

        if "intermittency" in self.probs:
            _safe_set(dataset, "intermittency_on_prob", self.probs["intermittency"])
            _safe_set(dataset, "pos_intermittency_on_prob", self.probs["intermittency"])
            _safe_set(dataset, "neg_intermittency_on_prob", self._clip("intermittency", self.probs["intermittency"] * 0.95))
        if "freq_shift" in self.probs:
            _safe_set(dataset, "jitter_prob", self.probs["freq_shift"])
            _safe_set(dataset, "pos_jitter_prob", self.probs["freq_shift"])
            _safe_set(dataset, "neg_jitter_prob", self._clip("freq_shift", self.probs["freq_shift"] * 1.2))
        if "time_masking" in self.probs:
            _safe_set(dataset, "time_masking", self.probs["time_masking"] > 0.0)
            if pipeline is not None:
                _safe_set(pipeline, "augment_add_TimeMasking.masking_length", int(4 + 28 * self.probs["time_masking"]))
        if "cluster" in self.probs and self.probs["cluster"] >= 0.5:
            _safe_set(dataset, "num_lines_type", "L")
        if "low_snr_sampling" in self.probs and self.probs["low_snr_sampling"] >= 0.5:
            _safe_set(dataset, "random_snr", True)
        return cfg
