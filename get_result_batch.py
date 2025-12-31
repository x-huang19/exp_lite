import os
import sys
from utils import summarize_snr_results


def find_txt_dirs(root_dir: str):
    txt_dirs = set()
    for dirpath, dirnames, _ in os.walk(root_dir):
        for d in dirnames:
            if not d.startswith("snr_"):
                continue
            conf_path = os.path.join(dirpath, d, "confusion.txt")
            if os.path.isfile(conf_path):
                txt_dirs.add(dirpath)
                break
    return sorted(txt_dirs)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python get_result_batch.py <root_dir>")
        return 1
    root_dir = sys.argv[1]
    txt_dirs = find_txt_dirs(root_dir)
    if not txt_dirs:
        print(f"No txt dirs found under: {root_dir}")
        return 1
    for txt_dir in txt_dirs:
        output_path = os.path.join(txt_dir, "result_total.txt")
        summarize_snr_results(txt_dir, output_path=output_path)
        print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
