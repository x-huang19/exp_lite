import os

# 读取不同信噪比下结果 写入文件便于转入execel内
# 0913_FLDNet-onlineger-lr1e-31e-6-outdim512-dropout0.5-framelength64
# 1105_FLDNet-onlineger-lr1e-31e-6-outdim512-dropout0.5-framelength256
# txt_file_dir = '/workplace/exp_lite/result/1106_FLDNet-onlineger-lr1e-31e-6-outdim512-randomlength/simulate_data_test_frame256/version_22/norandom_length/256/last.ckpt/'
txt_file_dir = '/workplace/exp_lite/result/1106_FLDNet-onlineger-lr1e-31e-6-outdim512-randomlength/simulate_data_test_frame256/version_22/norandom_length/256/last.ckpt/'
filedirs = ['snr_-10_val', 'snr_-12_val', 'snr_-14_val', 'snr_-16_val', 'snr_-18_val', 'snr_-20_val', 'snr_-22_val', 'snr_-24_val', 'snr_-26_val']
w_f = open('./result_total.txt', 'w')
w_f.write(txt_file_dir + '\n')
for filedir in filedirs:
    f = open(os.path.join(txt_file_dir, filedir, 'confusion.txt'), 'r')
    lines = [x.strip() for x in f.readlines()]
    recall = lines[3].split(':')[-1]
    far = lines[4].split(':')[-1]
    lla = lines[5].split(':')[-1]
    auc = lines[6].split(':')[-1]
    print(f'{filedir}', file=w_f)
    print(f'recall\t{recall}', file=w_f)
    print(f'far\t{far}', file=w_f)
    print(f'lla\t{lla}', file=w_f)
    print(f'auc\t{auc}', file=w_f)
    f.close()

w_f.close()