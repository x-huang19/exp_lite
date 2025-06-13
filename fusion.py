import sys
from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument('--dst', type=str)
parser.add_argument('--srcs', type=str, nargs='+')
parser.add_argument('--weights', type=float, nargs='+', default=None)
args = parser.parse_args()

srcs = args.srcs
weights = args.weights if args.weights is not None \
    else [1/len(srcs)] * len(srcs)
assert len(srcs) == len(weights)

scores = []
for src, w in zip(srcs, weights):
    t_scores = []
    for line in open(src):
        pre, score = line.strip().rsplit(maxsplit=1)
        t_scores.append([pre, float(score) * w])
    scores.append(t_scores)

f = open(args.dst, 'w')
for i in zip(*scores):
    pre = i[0][0]
    score = sum([s[1] for s in i]) / len(srcs)
    f.write(f'{pre} {score}\n')
f.close()