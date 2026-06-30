import os
import sys
import shutil
import tempfile
from pathlib import Path
from collections import defaultdict

from utils import summarize_snr_results


DIRECT_MODEL = "__direct__"


def _link_or_copy(src: Path, dst: Path):
    """优先创建软链接；失败时复制文件。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def collect_confusion_groups(root_dir: str):
    """
    收集 confusion.txt，并按汇总目录与模型名分组。

    支持：
    1. group_dir/snr_xxx/confusion.txt
    2. group_dir/snr_xxx/model_name/confusion.txt
    """
    root = Path(root_dir).resolve()
    groups = defaultdict(lambda: defaultdict(list))

    for conf_path in root.rglob("confusion.txt"):
        parent = conf_path.parent

        # 旧结构：group_dir/snr_xxx/confusion.txt
        if parent.name.startswith("snr_"):
            group_dir = parent.parent
            snr_name = parent.name
            groups[group_dir][DIRECT_MODEL].append((snr_name, conf_path))
            continue

        # 新结构：group_dir/snr_xxx/model_name/confusion.txt
        if parent.parent.name.startswith("snr_"):
            model_name = parent.name
            snr_dir = parent.parent
            group_dir = snr_dir.parent
            snr_name = snr_dir.name
            groups[group_dir][model_name].append((snr_name, conf_path))
            continue

    return groups


def summarize_nested_model(group_dir: Path, model_name: str, entries, output_path: Path):
    """
    将新结构临时整理成 summarize_snr_results 需要的结构：

    tmp/model_name/snr_xxx/confusion.txt
    """
    with tempfile.TemporaryDirectory(prefix=f"{model_name}_summary_") as tmp_dir:
        tmp_model_root = Path(tmp_dir) / model_name

        for snr_name, conf_path in entries:
            dst_conf = tmp_model_root / snr_name / "confusion.txt"
            _link_or_copy(conf_path, dst_conf)

        summarize_snr_results(str(tmp_model_root), output_path=str(output_path))


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python get_result_batch.py <root_dir>")
        return 1

    root_dir = sys.argv[1]
    groups = collect_confusion_groups(root_dir)

    if not groups:
        print(f"No confusion.txt found under: {root_dir}")
        return 1

    for group_dir, model_entries in sorted(groups.items(), key=lambda x: str(x[0])):
        # 兼容旧结构
        if DIRECT_MODEL in model_entries:
            output_path = group_dir / "result_total.txt"
            summarize_snr_results(str(group_dir), output_path=str(output_path))
            print(f"Saved: {output_path}")

        # 处理新结构
        nested_models = [m for m in model_entries.keys() if m != DIRECT_MODEL]
        single_nested_model = (len(nested_models) == 1 and DIRECT_MODEL not in model_entries)

        for model_name in sorted(nested_models):
            entries = model_entries[model_name]

            # 只有一个模型时，保持原来的 result_total.txt 命名；
            # 多个模型时，避免覆盖，输出 result_total_模型名.txt
            if single_nested_model:
                output_path = group_dir / "result_total.txt"
            else:
                output_path = group_dir / f"result_total_{model_name}.txt"

            summarize_nested_model(group_dir, model_name, entries, output_path)
            print(f"Saved: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())