import os
import random
import argparse

def process_folder(folder_paths, output_dir, settype, name):
    # 获取所有signal文件
    file_pairs = []
    for folder_path in folder_paths:
        file_pairs += [(f'{folder_path}/{f}', f'{folder_path}/{f}'.replace('_signal.npy', '_label.npy')) for f in os.listdir(folder_path) if f.endswith('_signal.npy')]
    
    if not file_pairs:
        return

    if settype == 'train':
    # 随机打乱并划分
        random.shuffle(file_pairs)
        split_idx = len(file_pairs) * 9 // 10
        train_set = file_pairs[:split_idx]
        val_set = file_pairs[split_idx:]
        
        # 写入文件
        base_name = os.path.basename(folder_path)
        with open(os.path.join(output_dir, f"{name}_train.txt"), 'w') as f:
            for s, l in train_set:
                f.write(f"{s} {l}\n")
        
        with open(os.path.join(output_dir, f"{name}_val.txt"), 'w') as f:
            for s, l in val_set:
                f.write(f"{s} {l}\n")
    else:

        base_name = os.path.basename(folder_path)
        with open(os.path.join(output_dir, f"{name}_test.txt"), 'w') as f:
            for s, l in file_pairs:
                f.write(f"{s} {l}\n")
def main():
    inputdir = [['/home/data/linedata/snr_-22_dB_TVSv2'], 
                ['/home/data/linedata/snr_-24_dB_TVSv2'], 
                ['/home/data/linedata/snr_-26_dB_TVSv2'], 
                ['/home/data/linedata/snr_-28_dB_TVSv2']]
    name = ['snr_-22_TVS', 'snr_-24_TVS', 'snr_-26_TVS', 'snr_-28_TVS']
    # 创建输出目录
    outputdir = '/home/data/exp_lite/data/specline'
    os.makedirs(outputdir, exist_ok=True)
    settype = 'test'
    # 处理每个文件夹
    for folder, name in zip(inputdir, name):
        process_folder(folder, outputdir, settype, name)

if __name__ == "__main__":
    main()
