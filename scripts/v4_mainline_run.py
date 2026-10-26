#!/usr/bin/env python
"""Run the frozen v4 cohort through existing training and shared evaluation.

No hyperparameter search: seed42 completes first, then common 6/7777;
A2-S without correspondence supervision is trained only at seed42.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import json
import os
import statistics
import shutil
import threading
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.run_artifacts import build_provenance, write_json_atomic


_REPORT_LOCK = threading.Lock()


def write_report(root, output_root=None):
    with _REPORT_LOCK:
        _write_report(root, output_root)


def _write_report(root, output_root=None):
    destination = Path(output_root or root)
    destination.mkdir(parents=True, exist_ok=True)
    checked_at = datetime.now(timezone.utc).isoformat()
    rows = []
    status_paths = list(root.glob('V4_MAINLINE_*/status.json'))
    if destination.resolve() != root.resolve():
        status_paths.extend(destination.glob('V4_MAINLINE_*/status.json'))
    # A continuation row owns its newer evaluation without altering original status.
    by_run = {path.parent.name: path for path in status_paths}
    for path in sorted(by_run.values()):
        status = json.loads(path.read_text())
        result = path.parent / 'eval' / 'last' / 'metrics.json'
        metrics = json.loads(result.read_text()) if result.exists() else {}
        evidence = [str(path)]
        evidence.extend(str(p) for p in path.parent.glob('**/last.ckpt'))
        evidence.extend(str(p) for p in path.parent.glob('**/config_final.yaml'))
        evidence.extend(str(p) for p in result.parent.glob('*.json'))
        terminal = all((result.parent / name).is_file() for name in
                       ('threshold.json', 'validation.json', 'metrics.json', 'cost.json'))
        observed = 'complete' if status.get('state') == 'complete' and terminal else status.get('state', 'unverified')
        if status.get('state') == 'complete' and not terminal:
            observed = 'incomplete_artifacts'
        rows.append({**status, 'run_dir': str(path.parent), 'reported_state': status.get('state'), 'state': observed,
                     'metrics': metrics, 'evidence': evidence,
                     'process_state': 'unverified (consult timestamped runtime inspection)'})
    failures_path = root / 'failures.json'
    failures = json.loads(failures_path.read_text()) if failures_path.exists() else []
    hmm_path = root / 'HMM/eval/hmm/metrics.json'
    hmm = json.loads(hmm_path.read_text()) if hmm_path.exists() else {}
    external_path = destination / 'external_status.json'
    external = json.loads(external_path.read_text()) if external_path.exists() else {}
    for key in ('cau', 'semi_synthetic', 'native_real'):
        external.setdefault(key, {'state': 'unverified', 'blocker': 'No checked status supplied',
                                 'evidence': [], 'next_step': 'Inspect actual source and artifacts'})
    cau = [row for row in rows if row.get('rung') == 'CAU']
    queue_path = destination/'continuation_status.json'
    queue = json.loads(queue_path.read_text()) if queue_path.exists() else None
    if queue and not cau:
        external['cau'].update(state='queued' if queue['state'].startswith('waiting') else queue['state'],
                               queue_evidence=str(queue_path),
                               blocker=queue.get('error') or f"continuation: {queue['state']}; original coordinator PID {queue.get('after_pid')}")
    if cau:
        external['cau'] = {**external['cau'], 'runs': cau,
                           'state': 'complete' if len(cau)==3 and all(r['state'] == 'complete' for r in cau) else 'in_progress'}
        external['cau']['blocker'] = None if external['cau']['state']=='complete' else [
            {'run':r['run'],'state':r['state']} for r in cau if r['state']!='complete'] or 'remaining common seeds pending'
    semi_results = sorted(destination.glob('V4_MAINLINE_*/eval/semi_synthetic/metrics.json'))
    if semi_results:
        external['semi_synthetic'].update(
            state='complete' if len(semi_results)==9 else 'quantitative_partial',
            result_evidence=[str(p) for p in semi_results],
            blocker=None if len(semi_results)==9 else f'{len(semi_results)}/9 planned model-seed external evaluations complete')
    native_results = sorted(destination.glob('real20/qualitative-*/status.json'))
    if native_results:
        external['native_real'].update(state='qualitative_only',
                                       result_evidence=[str(p) for p in native_results])
    payload = {'protocol': 'V4_MAINLINE', 'report_schema': 2, 'checked_at': checked_at,
               'source_run_root': str(root), 'rows': rows, 'failed_attempts': failures,
               'traditional_hmm': hmm, 'external_validation': external, 'continuation': queue,
               'missing': {key: value for key, value in external.items() if value.get('state') != 'complete'}}
    lines = ['# v4-mainline / A2-S 实验结果记录', '',
             f'核对时间：{checked_at}；原运行目录：{root}。',
             'status 是运行声明；完成还需终态评价产物。进程活性以有时间戳的只读核对为准。', '',
             '基点 58e8867。旧 P5_H0 结果仅为历史回归，不与 v4 标签语义混排。', '',
             '具体增量：物理存续/非零弱化/未知缺失分别表示，固定弱线与背景后添加强邻线；',
             'A2-S 只替换有界双向对应与 null 归一化读取，保留原骨干、decoder、local 路径。', '',
             '本轮补充：validation metadata贯通、真实offset/null熵与目标ID/粗格中心诊断；',
             'CAU论文复现接口与共同预算接入；只读SIO解码、独立录音半合成配对和原生定性图。', '',
             '正式预算沿用 P5_H0：27 epochs × 5400 samples，batch 4，LR 3e-5；',
             'SNR -20/-22/-24/-26/-28 各3 epochs，混合12 epochs。共同 seeds 42→6→7777；',
             '仅一次 seed42 无 L_corr；lambda_corr=0.1。GPU仅4/5。', '',
             '评价：val 上固定网格校准到背景像素 FAR≤0.001，随后冻结 test 阈值；',
             '原格1Hz，定位报告匹配条件及未匹配率。无法分离、域外与碰撞子集保留。', '',
             '| Run | 状态 | 弱帧召回 | off误补 | 频率MAE Hz | 未匹配 |',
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
            lines.append('检测收益判断：' + ('当前共同 seeds 平均弱帧召回有增量；仍须同时检查定位、错配、off 与独立背景。'
                         if statistics.mean(weak)>0 else '当前共同 seeds 平均弱帧召回无正增量，不支持以此证据保留新增结构。'))
    else:
        lines.append('正式共同 test 尚未完成，无模型收益结论。')
    lines.extend(['', '成本（同 A40、batch4、FP16；前/反向峰值及实际耗时）：'])
    for row in rows:
        cost_path = Path(row['run_dir']) / 'eval/last/cost.json'
        if cost_path.exists():
            cost = json.loads(cost_path.read_text())
            lines.append(f"- {row['run']}: params={cost['parameters']}, forward={cost['forward_ms']:.2f}ms, forward+backward={cost['forward_backward_ms']:.2f}ms, peak={cost['forward_backward_peak_bytes']/2**30:.3f}GiB; training={row.get('training_seconds')}s")
    if hmm:
        lines.append(f"- HMM: test {hmm.get('sample_count')} samples, inference {hmm.get('inference_seconds')}s (CPU)")
    lines.extend(['', '失败与责任边界：初次正式启动因 v4 漏接旧生成器已有的有界重试而在 batch30 中止，',
                  '两模型失败记录均保留于 failed_attempts/startup-01；修复只重试场景 RNG，未放宽物理约束。',
                  '对应 loss 的 FP16 零概率、off/同格其他分量冲突已在主运行前修正。',
                  '模型失败归因需结合 by_condition 碰撞/域外分层及有限对应图；分数下降本身不证明粗格混叠。', '',

                  '传统 HMM 复用挂载的既有实现及默认参数，输出二值 mask，成本单列。',
                  '有限诊断图位于各 eval/last/figures。未做 A2-FBR、memory/restore 或额外结构消融。'])
    lines.extend(['', '外部比较与验证（读取实际状态文件；未检查保持未核实）：'])
    for key, value in external.items():
        lines.extend([f"- {key}: {value.get('state', 'unverified')}; 核实时间={value.get('checked_at', '未核实')}",
                      f"  阻塞：{value.get('blocker', '未核实')}；下一步：{value.get('next_step', '未核实')}",
                      f"  证据：{value.get('evidence', [])}",
                      f"  限制：{value.get('limitations', '未核实')}"])
    if semi_results:
        lines.extend(['', '半合成外测：仅注入分量及审阅频带，冻结各模型simulation-val阈值；不是原生准确率。',
                      '| Run | test样本 | 弱帧召回 | off误补 | 频率MAE Hz | 未匹配 | 邻强冲突proxy |',
                      '|---|---|---|---|---|---|---|'])
        for path in semi_results:
            result=json.loads(path.read_text())
            values=result['paired_scene']['overall']
            lines.append('| {} | {} | {} | {} | {} | {} | {} |'.format(path.parents[2].name,
                result.get('sample_count'),values.get('weak_frame_recall'),values.get('off_false_fill_ratio'),
                values.get('frequency_mae_hz'),values.get('unmatched_line_frame_ratio'),
                values.get('weak_strong_neighbor_mismatch_ratio')))
    diagnostic = destination/'diagnostics/A2-S-seed42-epoch4/validation_diagnostic.json'
    if diagnostic.exists():
        evidence = json.loads(diagnostic.read_text())
        losses = [row.get('loss_corr') for row in evidence['losses']]
        lines.extend(['', f"补验证：已有A2-S epoch={evidence['checkpoint_epoch']}、step={evidence['global_step']}，四个val配对样本L_corr={losses}。",
                      f'证据：{diagnostic}；这是中间checkpoint接线/对应诊断，不是完整test或收益比较。'])
        corr_path = diagnostic.parent/'figures/correspondence.json'
        if corr_path.exists():
            for scene in json.loads(corr_path.read_text())['scenes']:
                event = [q for q in scene['queries'] if q.get('query_kind')=='target_event']
                usable = [q for q in event if q['supervised'] and not q['ignored']]
                positives = [q for q in usable if q['same_line_support_mass'] is not None]
                nulls = [q for q in scene['queries'] if q.get('query_kind')=='supervised_null']
                same = statistics.mean(q['same_line_support_mass'] for q in positives) if positives else None
                null_mass = statistics.mean(q['null_mass'] for q in nulls) if nulls else None
                overlap = sum(q['same_neighbor_support_overlap'] for q in usable)
                lines.append(f"- {scene['variant']}: event queries={len(event)}, supervised={len(usable)}, ignored={sum(q['ignored'] for q in event)}; same-line support mass={same}; separate null queries mean mass={null_mass}; same/neighbor support overlap={overlap}.")
            lines.extend(['单帧off会落入四帧mixed单元，D的这些查询按原监督合同忽略；不能将其当正确null或恢复成功。',
                          '对应质量仅为固定少量查询；同线/邻线候选支持可重叠，概率质量不能直接当线实例身份准确率。'])
    lines.extend(['', '指标边界：弱段任一帧命中只代表段至少检出一次；须同时读逐弱帧召回。',
                  '邻强冲突是检测代理，不能证明实际借错线；搜索域覆盖只是GT几何覆盖。',
                  'HMM采用原生二值工作点，不能与val目标FAR=0.001的模型直接作等误警排名。'])
    # Keep each old and new report as evidence, including legacy unversioned files.
    history = destination / 'report_history'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    snapshot = history / stamp
    snapshot.mkdir(parents=True)
    for name in ('results.md', 'unified_results.json'):
        previous = destination / name
        if previous.exists():
            shutil.copy2(previous, snapshot / ('previous_' + name))
    write_json_atomic(str(snapshot / 'unified_results.json'), payload)
    (snapshot / 'results.md').write_text('\n'.join(lines) + '\n')
    shutil.copy2(snapshot / 'unified_results.json', destination / 'unified_results.json')
    shutil.copy2(snapshot / 'results.md', destination / 'results.md')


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
               '--config-name', 'train_v4_cau' if rung == 'CAU' else 'train_v4_mainline', '--run-root', str(root),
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
    parser.add_argument('--output-root', type=Path, help='separate report destination; original run tree remains read-only')
    parser.add_argument('--after-pid', type=int, action='append', default=[], help='wait for owned jobs to exit before the final report')
    args = parser.parse_args()
    root = args.run_root.resolve()
    if args.report_only:
        for pid in args.after_pid:
            # The frozen Python build lacks os.pidfd_open. GNU tail provides
            # a native wait without repeatedly querying training/GPU state.
            subprocess.run(["tail", f"--pid={pid}", "--sleep-interval=60", "-f", "/dev/null"], check=True)
        write_report(root, args.output_root)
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
