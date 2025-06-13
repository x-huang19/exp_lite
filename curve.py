import argparse
import matplotlib.pyplot as plt

from sklearn.metrics import (DetCurveDisplay, RocCurveDisplay, auc, det_curve,
                             roc_curve)

parser = argparse.ArgumentParser()
parser.add_argument('sn', nargs='*')
parser.add_argument('--prefix', default='')

def load_scores(fscores):
    scores = []
    flags = []
    for line in open(fscores):
        _, _, flag, score = line.strip().split()
        scores.append(float(score))
        flags.append(bool(int(flag)))
    return scores, flags

def draw_det(fig, scores, flags, name='det'):
    fpr, fnr, _ = det_curve(flags, scores, pos_label=1)
    det_disp = DetCurveDisplay(fpr=fpr, fnr=fnr, estimator_name=name)
    det_disp.plot(fig)

def draw_roc(fig, scores, flags, name='roc'):
    fpr, tpr, _ = roc_curve(flags, scores, pos_label=1)
    roc_auc = auc(fpr, tpr)
    roc_disp = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc, estimator_name=name)
    roc_disp.plot(fig)

if __name__ == '__main__':
    args = parser.parse_args()
    plt.figure()
    fig = plt.gca()
    for i in args.sn:
        fs, n = i.split(',')
        s, f = load_scores(fs)
        draw_det(fig, s, f, n)
    plt.savefig(f'{args.prefix}det.png')

    plt.figure()
    fig = plt.gca()
    for i in args.sn:
        fs, n = i.split(',')
        s, f = load_scores(fs)
        draw_roc(fig, s, f, n)
    plt.savefig(f'{args.prefix}roc.png')


    # draw_det(scores, flags, f'{args.prefix}det.png', name)
    # draw_roc(scores, flags, f'{args.prefix}roc.png', name)