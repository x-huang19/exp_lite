import sys
from utils import summarize_snr_results


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python get_result.py <txt_file_dir> [output_path]")
        return 1
    txt_file_dir = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "./result_total.txt"
    summarize_snr_results(txt_file_dir, output_path=output_path)
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
