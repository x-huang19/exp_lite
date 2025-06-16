import numpy as np
import random
from scipy import signal
from matplotlib import pyplot as plt
import scipy
from pytorch_lightning import seed_everything

def generate_spec(snr: int = -20, 
                  num_lines_type: str = 'S', 
                  intermittency: bool = True, 
                  freq_shift: bool = True,
                  group: bool = True,
                  block_size: list = [2, 5],        
                  intermittency_on_prob: float = 0.7,
                  intermittency_on_variation: list = [0.7, 1.3],
                  intermittency_offscale: float = 0.2,
                  jitter_prob: float = 0.05,
                  jitter_range: int = 2,
                  n_freq: int = 256,
                  n_frames: int = 150
                  ):
    
    M = n_frames
    T = 2000
    fs = 2000
    if num_lines_type == 'S':
        num_lines_conf = {1: random.randint(1, 4), 2: random.randint(1, 2), 5: 0}
    else:
        num_lines_conf = {1: random.randint(4, 6), 2: random.randint(1, 3), 5: 0}

    freq_intervals_conf = {}
    total_freq_intervals = []
    freq_list = {}
    for line_type in num_lines_conf.keys():
        freq_intervals = []
        freq_lists = []
        while len(freq_intervals) < num_lines_conf[line_type]:
            start_freq = random.randint(10, n_freq - 5)
            end_freq = start_freq + 5
            overlap = False
            for s, e in total_freq_intervals:
                if not (end_freq < s or start_freq > e):
                    overlap = True
                    break
            if not overlap:
                total_freq_intervals.append((start_freq, end_freq))
                freq_intervals.append((start_freq, end_freq))
                if line_type == 1 or line_type == 5:
                    freq_lists.append(random.randint(start_freq, end_freq))

        freq_intervals_conf[line_type] = freq_intervals
        freq_list[line_type] = freq_lists 

    # 成簇      
    if group:
        nums_group = random.randint(2,3)
        create = False
        while True:
            start_freq = random.randint(10, n_freq - 5)
            end_freq = start_freq + nums_group * 3
            overlap = False
            for s, e in total_freq_intervals:
                if not (end_freq < s or start_freq > e):
                    overlap = True
                    break
                
            if not overlap:
                total_freq_intervals.append((start_freq, end_freq))
                temp_freq_list = random.sample(list(range(start_freq, end_freq + 1, 3)), nums_group)
                for cell in temp_freq_list:
                    freq_list[1].append(cell)
                break

    freqs = {t: [] for t in [1,2]}
    freq_list_type1 = freq_list[1]
    for k in range(len(freq_list_type1)):
        f = freq_list_type1[k]
        freqs[1].append((np.full(M, f), np.full(M, f))) # 生成恒定频率序列
        # print("k1: %s"%(f))
    
    # # 类型2：生成线性变化频率信号
    k2 = num_lines_conf.get(2)
    for k in range(k2):
        freq_start, freq_end = freq_intervals_conf[2][k]
        f_start = np.random.uniform(freq_start, freq_end)  # 随机起始频率
        f_end= np.random.uniform(freq_start, min(freq_end, freq_start + 4))  # 随机结束频率(大于起始频率)
        freqs[2].append((np.linspace(f_start, f_end, M), np.linspace(f_start, f_end, M)))  # 生成线性变化频率序列

    freq_dict = freqs
    all_freqs = []
    for type_key in sorted(freq_dict.keys()):
        all_freqs.extend(freq_dict[type_key])
    K = len(all_freqs)  # 总频率线数量

    total_lines = sum([len(v) for v in freq_list.values()]) + num_lines_conf[2]
    base_amps = [round(random.uniform(0.5, 1), 2) for _ in range(total_lines)] # aug1 强弱线谱
    t = np.arange(T)  # 时间序列
    an = np.tile(base_amps, (M, 1))

    # aug2 幅度中断和幅度扰动
    if intermittency:

        for k in range(K):
            frame_idx = 0
            while frame_idx < M:
                # 决定块的状态和大小
                is_on = np.random.random() < intermittency_on_prob
                block_length = random.randint(block_size[0], block_size[1]+1)
                end_idx = min(frame_idx + block_length, M)
                
                if is_on:
                    segment_variation = np.random.uniform(intermittency_on_variation[0], intermittency_on_variation[1])
                    an[frame_idx:end_idx, k] *= segment_variation
                else:
                    an[frame_idx:end_idx, k] *= intermittency_offscale  # 减弱但不完全消失
                frame_idx = end_idx        

    # aug3 频率扰动并生成时域信号
    a = an
    a = np.maximum(a, 0.0)
    phi = np.random.uniform(0, 2*np.pi, size=(M, K))  # 随机生成初始相位

    # 生成信号
    S = np.zeros((M, T))  # 初始化信号矩阵 帧
    label = np.zeros((M, n_freq))  # 初始化标签矩阵 帧
    for m in range(M):  # 对每一帧
        for k in range(K):  # 对每个频率分量
            # 根据频率线的类型获取当前频率值
            total_length = 0
            for freq_type in range(1,6):
                if k < total_length + len(freq_dict[freq_type]):
                    idx = k - total_length
                    f_total, label_total = freq_dict[freq_type][idx]
                    f = f_total[m]
                    if freq_shift:
                        if random.random() < jitter_prob:
                            f += np.random.uniform(-jitter_range, jitter_range)
                    label_m = label_total[m]
                    break
                total_length += len(freq_dict[freq_type])
            tempf = int(np.floor(label_m)) if np.floor(label_m) < n_freq else n_freq - 1
            label[m, tempf] = 1 if a[m,k] else 0  # 标记频率 标签不考虑频率漂移

            # 使用余弦函数合成信号
            S[m] += a[m,k] * np.cos(2*np.pi * f * t/fs + phi[m,k])

    # 添加高斯白噪声
    signal_power = np.mean(a**2/2)  # 计算信号功率
    snr_linear = 10**(snr/10)  # 将dB转换为线性比例
    noise_var = signal_power / snr_linear  # 计算噪声方差
    noise = np.random.normal(0, np.sqrt(noise_var), S.shape)  # 生成高斯白噪声

    # 将噪声加入信号
    S += noise
    S = S.reshape(-1)
    _, _, Sxx = scipy.signal.spectrogram(S, fs, nperseg=T, noverlap=0)

    Sxx_cropped = Sxx[:n_freq, :n_frames].T

    return Sxx_cropped, label

seed_everything(777)

for i in range(20):
    spec, label = generate_spec()

    a = spec
    b = label
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

    # 绘制 a
    im1 = ax1.imshow(a, aspect='auto', origin='lower')
    ax1.set_title('a')
    fig.colorbar(im1, ax=ax1)

    # 绘制 b
    im2 = ax2.imshow(b, aspect='auto', origin='lower')
    ax2.set_title('b')
    fig.colorbar(im2, ax=ax2)

    plt.tight_layout()
    plt.savefig(f'./log/simulate_data_png/test_generate_loop2{i}.png')
    print(f"图像已保存到 ./test_generate_loop2{i}.png")