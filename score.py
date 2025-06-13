from argparse import ArgumentParser
from pathlib import Path
from src.eval import cal_mAP
from src.utils import calc_eer, calc_minDCF

parser = ArgumentParser()
parser.add_argument('mode', type=str)
parser.add_argument('score', type=str, nargs='+')
parser.add_argument('--ptar', type=float, nargs='+', default=[0.01])
parser.add_argument('--ow', type=str, default='false')
args = parser.parse_args()

def get_score(fscore):
    lines = [line.strip() for line in open(fscore)]
    scores = []
    flags = []
    for line in lines:
        enroll, test, flag, dist = line.split()
        scores.append(float(dist))
        flags.append(int(flag))
    return scores, flags

if __name__ == '__main__':
    mode = args.mode
    if mode == 'sv':
        for fscore in args.score:
            print(fscore)
            fmetric = fscore.replace('score', 'metric')
            if Path(fmetric).exists() and args.ow == 'false':
               [print(line.strip()) for line in open(fmetric)]
               continue
            scores, flags = get_score(fscore)
            eer, threshe = calc_eer(scores, flags)
            res1 = f'EER\tth_eer'
            res2 = f'{eer*100:.3f}%\t{threshe:.3f}'
            for ptar in args.ptar:
                min_dcf, thresh = calc_minDCF(scores, flags, 1, 1, ptar)
                res1 += f'\tDCF{str(ptar)}\tth_dcf'
                res2 += f'\t{min_dcf:.3f}\t{thresh:.3f}'
            # res1 = f'EER\tDCF{str(args.ptar)}\tth_eer\tth_dcf'
            # res2 = f'{eer*100:.3f}%\t{min_dcf:.5f}\t{threshe:.5f}\t{thresh:.5f}'
            print(f'{res1}\n{res2}')
            with open(fmetric, 'w') as f:
                f.write(f'{res1}\n{res2}\n')
    elif mode == 'sr':
        for top10_meta in args.score:
            print(top10_meta)
            cal_mAP(top10_meta)
    else:
        raise NotImplementedError(f'mode {mode} not implemented yet')