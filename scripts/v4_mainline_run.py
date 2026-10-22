#!/usr/bin/env python
"""Run the frozen v4 cohort through existing training and shared evaluation.

No hyperparameter search: seed42 completes first, then common 6/7777;
A2-S without correspondence supervision is trained only at seed42.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import select
import statistics
import threading
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.run_artifacts import build_provenance, write_json_atomic


_REPORT_LOCK = threading.Lock()


def write_report(root):
    with _REPORT_LOCK:
        _write_report(root)


def _write_report(root):
    rows = []
    for path in sorted(root.glob('V4_MAINLINE_*/status.json')):
        status = json.loads(path.read_text())
        result = path.parent / 'eval' / 'last' / 'metrics.json'
        metrics = json.loads(result.read_text()) if result.exists() else {}
        rows.append({**status, 'metrics': metrics})
    failures_path = root / 'failures.json'
    failures = json.loads(failures_path.read_text()) if failures_path.exists() else []
    hmm_path = root / 'HMM/eval/hmm/metrics.json'
    hmm = json.loads(hmm_path.read_text()) if hmm_path.exists() else {}
    payload = {'protocol': 'V4_MAINLINE', 'rows': rows, 'failed_attempts': failures, 'traditional_hmm': hmm,
               'missing': ['CAU author implementation unavailable',
                           'verified real-recording decoder/background and native labels unavailable']}
    write_json_atomic(str(root / 'unified_results.json'), payload)
    lines = ['# v4-mainline / A2-S 实验结果记录', '',
             '状态以各 run/status.json 和 unified_results.json 为准；运行中不代表已取得模型收益。', '',
             '基点 58e8867。旧 P5_H0 结果仅为历史回归，不与 v4 标签语义混排。', '',
             '具体增量：物理存续/非零弱化/未知缺失分别表示，固定弱线与背景后添加强邻线；',
             'A2-S 只替换有界双向对应与 null 归一化读取，保留原骨干、decoder、local 路径。', '',
             '正式预算沿用 P5_H0：27 epochs × 5400 samples，batch 4，LR 3e-5；',
             'SNR -20/-22/-24/-26/-28 各3 epochs，混合12 epochs。共同 seeds 42→6→7777；',
             '仅一次 seed42 无 L_corr；lambda_corr=0.1。GPU仅4/5。', '',
             '评价：val 上固定网格校准到背景像素 FAR≤0.001，随后冻结 test 阈值；',
             '原格1Hz，定位报告匹配条件及未匹配率。无法分离、域外与碰撞子集保留。', '',
             '| Run | 状态 | 弱段召回 | off误补 | 频率MAE Hz | 未匹配 |',
             '|---|---|---|---|---|---|']
    for row in rows:
        paired = row.get('metrics', {}).get('paired_scene', {}).get('overall', {})
        lines.append('| {} | {} | {} | {} | {} | {} |'.format(
            row['run'], row['state'], paired.get('weak_frame_recall', '待结果'),
            paired.get('off_false_fill_ratio', '待结果'), paired.get('frequency_mae_hz', '待结果'),
            paired.get('unmatched_line_frame_ratio', '待结果')))
    if hmm:
        values = hmm.get('paired_scene', {}).get('overall', {})
        lines.append('| HMM | complete | {} | {} | {} | {} |'.format(
            values.get('weak_frame_recall'), values.get('off_false_fill_ratio'),
            values.get('frequency_mae_hz'), values.get('unmatched_line_frame_ratio')))
    lines.extend(['', '各行定位匹配为逐帧一对一、频率容差2 Hz；宽预测最多领取一个分量成功。', '',
                  '配对增量（A2-S − A2；off/定位/错配越低越好）：'])
    deltas = {}
    for seed in (42, 6, 7777):
        pair = {row['rung']: row for row in rows if row['seed'] == seed and row['state'] == 'complete'}
        if not all(rung in pair for rung in ('A2','A2-S')):
            continue
        for metric in ('weak_frame_recall', 'frequency_mae_hz', 'unmatched_line_frame_ratio',
                       'weak_strong_neighbor_mismatch_ratio', 'off_false_fill_ratio'):
            values = [pair[r]['metrics']['paired_scene']['overall'].get(metric) for r in ('A2','A2-S')]
            if all(v is not None for v in values):
                delta = values[1] - values[0]
                deltas.setdefault(metric, []).append(delta)
                lines.append(f'- seed {seed}, {metric}: {delta:+.6f}')
    if deltas:
        lines.append('')
        for metric, values in deltas.items():
            deviation = statistics.stdev(values) if len(values) > 1 else None
            lines.append(f'{metric}: 共同 seeds 的差值均值 {statistics.mean(values):+.6f}，SD {deviation}，n={len(values)}。')
        weak = deltas.get('weak_frame_recall', [])
        if weak:
            lines.append('检测收益判断：' + ('当前共同 seeds 平均弱段召回有增量；仍须同时检查定位、错配、off 与独立背景。'
                         if statistics.mean(weak)>0 else '当前共同 seeds 平均弱段召回无正增量，不支持以此证据保留新增结构。'))
    else:
        lines.append('正式共同 test 尚未完成，无模型收益结论。')
    lines.extend(['', '成本（同 A40、batch4、FP16；前/反向峰值及实际耗时）：'])
    for row in rows:
        cost_path = root / row['run'] / 'eval/last/cost.json'
        if cost_path.exists():
            cost = json.loads(cost_path.read_text())
            lines.append(f"- {row['run']}: params={cost['parameters']}, forward={cost['forward_ms']:.2f}ms, forward+backward={cost['forward_backward_ms']:.2f}ms, peak={cost['forward_backward_peak_bytes']/2**30:.3f}GiB; training={row.get('training_seconds')}s")
    if hmm:
        lines.append(f"- HMM: test {hmm.get('sample_count')} samples, inference {hmm.get('inference_seconds')}s (CPU)")
    lines.extend(['', '失败与责任边界：初次正式启动因 v4 漏接旧生成器已有的有界重试而在 batch30 中止，',
                  '两模型失败记录均保留于 failed_attempts/startup-01；修复只重试场景 RNG，未放宽物理约束。',
                  '对应 loss 的 FP16 零概率、off/同格其他分量冲突已在主运行前修正。',
                  '模型失败归因需结合 by_condition 碰撞/域外分层及有限对应图；分数下降本身不证明粗格混叠。', '',

                  '未闭环：CAU 无可核实作者实现，列为缺失主比较行；不以自创 U-Net 代替 CAU。',
                  '实测 SIO 文件存在但缺可核实解码器与采样/通道合同，未声称完成半合成或原生实测。',
                  '传统 HMM 复用挂载的既有实现及默认参数，输出二值 mask，成本单列。',
                  '有限诊断图位于各 eval/last/figures。未做 A2-FBR、memory/restore 或额外结构消融。'])
    (root / 'results.md').write_text('\n'.join(lines) + '\n')


def train_and_evaluate(root, rung, seed, gpu, workers):
    name = f'V4_MAINLINE_{rung}_seed{seed}'
    run = root / name
    run.mkdir(parents=True, exist_ok=True)
    status_path = run / 'status.json'
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        if previous['state'] == 'complete':
            return 0
        raise RuntimeError(f'{name} exists in state {previous["state"]}; investigate before restarting')
    status = {'run': name, 'state': 'training', 'gpu': gpu, 'seed': seed,
              'rung': rung, 'start_time': time.time(), 'provenance': build_provenance(str(ROOT))}
    command = [sys.executable, str(ROOT / 'scripts/trajlg_formal_launch.py'),
               '--rung', rung, '--model-seed', str(seed), '--protocol', 'V4_MAINLINE',
               '--config-name', 'train_v4_mainline', '--run-root', str(root),
               '--manifest', str(root / 'data/manifest.json'), '--num-workers', str(workers),
               '--gpu', str(gpu), '--execute']
    status['command'] = command
    write_json_atomic(str(status_path), status)
    write_report(root)
    with (run / 'cohort.log').open('w') as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        status['training_exit_code'] = result.returncode
        status['training_seconds'] = time.time() - status['start_time']
        if result.returncode == 0:
            status['state'] = 'evaluating'
            write_json_atomic(str(status_path), status)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/v4_mainline_evaluate.py'),
                                     '--run-dir', str(run)], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            status['evaluation_exit_code'] = result.returncode
    status['state'] = 'complete' if result.returncode == 0 else 'failed'
    status['total_seconds'] = time.time() - status['start_time']
    write_json_atomic(str(status_path), status)
    write_report(root)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=ROOT / 'runs/v4_mainline')
    parser.add_argument('--num-workers', type=int, default=12)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--after-pid', type=int, action='append', default=[], help='wait for owned jobs to exit using Linux pidfd')
    args = parser.parse_args()
    root = args.run_root.resolve()
    if args.report_only:
        for pid in args.after_pid:
            try:
                descriptor = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            try:
                select.select([descriptor], [], [])
            finally:
                os.close(descriptor)
        write_report(root)
        return
    if not (root / 'data/manifest.json').exists():
        raise FileNotFoundError('Generate and check v4 physical/split manifest before formal training')
    # Strict stage barrier: finish both seed42 principal runs before confirmations.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in (42, 6, 7777):
            results = list(pool.map(lambda job: train_and_evaluate(root, *job, args.num_workers),
                                    [('A2', seed, 4), ('A2-S', seed, 5)]))
            if any(results):
                raise RuntimeError(f'formal seed{seed} failed; see status/log (no automatic scientific changes)')
            if seed == 42:
                code = train_and_evaluate(root, 'A2-S-no-corr', 42, 4, args.num_workers)
                if code:
                    raise RuntimeError('single no-corr control failed')
    write_report(root)


if __name__ == '__main__':
    main()
