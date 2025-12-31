import os
from typing import Iterable, List, Optional

DEFAULT_SNR_VALUES = list(range(-10, -30, -2))  # -10, -12, ..., -28
DEFAULT_METRICS = ["recall", "far", "lla", "auc"]

def summarize_snr_results(
    txt_file_dir: str,
    output_path: str = "./result_total.txt",
    snr_values: Optional[Iterable[int]] = None,
    metrics: Optional[List[str]] = None,
) -> str:
    snr_values = list(snr_values) if snr_values is not None else DEFAULT_SNR_VALUES
    metrics = list(metrics) if metrics is not None else DEFAULT_METRICS
    results = {m: [] for m in metrics}

    for snr in snr_values:
        filedir = f'snr_{snr}_val'
        path = os.path.join(txt_file_dir, filedir, 'confusion.txt')
        if not os.path.exists(path):
            values = {m: "NA" for m in metrics}
        else:
            with open(path, 'r') as f:
                lines = [x.strip() for x in f.readlines()]
            try:
                values = {
                    "recall": lines[3].split(':')[-1],
                    "far": lines[4].split(':')[-1],
                    "lla": lines[5].split(':')[-1],
                    "auc": lines[6].split(':')[-1],
                }
            except (IndexError, ValueError):
                values = {m: "NA" for m in metrics}
        for m in metrics:
            results[m].append(values.get(m, "NA"))

    with open(output_path, 'w') as w_f:
        header = ["指标"] + [f"snr{snr}" for snr in snr_values]
        w_f.write("\t".join(header) + "\n")
        for m in metrics:
            row = [m] + results[m]
            w_f.write("\t".join(row) + "\n")
    return output_path
