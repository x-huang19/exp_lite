from multiprocessing.sharedctypes import Value
import sys
from re import split

import numpy as np
from tqdm import tqdm

def transfer2cnsrc2022(fori, fdst):
    with open(fori) as ori, \
        open(fdst, 'w') as dst:
        for line in tqdm(ori, miniters=1000):
        #enroll/id00800-enroll.wav test/id00800-speech-01-001.wav 1 0.889866292476654
            enroll, test, flag, score = line.strip().split()
            enroll = split('/|-', enroll)[1]
            test = split('\.|/', test)[1]
            dst.write(f'{enroll} {test} {score}\n')

def transfer2voxsrc(fori, fdst):
    with open(fori) as ori, \
        open(fdst, 'w') as dst:
        lines = [line.strip().rsplit(maxsplit=1) for line in ori]
        score = np.array([float(line[1]) for line in lines])
        ma, mi = max(score), min(score)
        score = (score - mi) / (ma - mi)
        [dst.write(f'{j} {i[0]}\n') for i, j in zip(lines, score)]

if __name__ == '__main__':
    mod = sys.argv[1]
    ori = sys.argv[2]
    dst = sys.argv[3]
    if mod == 'cnsrc2022':
        transfer2cnsrc2022(ori, dst)
    elif mod == 'voxsrc':
        transfer2voxsrc(ori, dst)
    else:
        raise ValueError(f'invalid mod: {mod}')