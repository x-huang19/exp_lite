from argparse import ArgumentParser

import torch
import kaldiio

from src.eval import compute_similarity_mat

def get_args():
    parser = ArgumentParser()
    parser.add_argument('mode', type=str)
    parser.add_argument('cnt', type=str)
    parser.add_argument('weight', type=str)
    parser.add_argument('--enroll', type=str, nargs='+')
    parser.add_argument('--test', type=str, nargs='+')
    parser.add_argument('--fscore', type=str, nargs='+')
    parser.add_argument('--normalize', type=str, choices=['global', 'row', 'none'], default='none')
    parser.add_argument('--cohort-mean', type=str, nargs='+')
    parser.add_argument('--cohort-topk', type=int, default=500)
    parser.add_argument('--plda-testnorm', type=str, nargs='+')
    parser.add_argument('--score-norm-mode', type=str, default='snorm')

    return parser.parse_args()          

def load_mat(scp):
    mat = [torch.tensor(v, dtype=torch.float32) for k, v in kaldiio.ReadHelper(f'scp:{scp}')]
    return torch.concat(mat) if len(mat[0].shape) == 2 else torch.stack(mat)

def load_plda_score(fscore):
    mat = []
    vec = []
    pre = ''
    for line in open(fscore):
        k, v, s = line.strip().split()
        if k != pre:
            mat.append(vec)
            vec = []
            pre = k
        vec.append(float(s))
    mat.append(vec)
    return torch.tensor(mat[1:], dtype=torch.float32)

def load_cnt(fcnt):
    cnt = [int(line.split()[-1]) for line in open(fcnt)]
    s = sum(cnt)
    pre = [0]
    for c in cnt:
        pre.append(pre[-1] + c)
    m1 = []
    for c, p in zip(cnt, pre):
        z = torch.zeros(s)
        z[p:p+c] = True
        m1.append(z)
    return cnt, pre

def load_weight(fweight):
    return {i: float(j) for i, j in enumerate(open(fweight).readlines())}

def norm(score: torch.Tensor, opt):
    if opt == 'none':
        return score
    elif opt == 'global':
        ma = score.max()
        mi = score.min()
        return (score - mi) / (ma - mi)
    elif opt == 'row':
        ma = score.max(1)[0].unsqueeze(1)
        mi = score.min(1)[0].unsqueeze(1)
        return (score - mi) / (ma - mi)
    else:
        raise(f'invalid norm option: {opt}')

def load_cohort(cohort):
    spk2mean = torch.load(cohort)
    mat = torch.stack([v for v in spk2mean.values()])
    return mat

def get_topk_mean_std(sim: torch.Tensor, topk):
    top, _ = sim.topk(topk)
    topk_s, topk_m = torch.std_mean(top, dim=1)
    return topk_m, topk_s

def compute_topk_mean_std(mat, cohort, topk):
    sim: torch.Tensor = compute_similarity_mat(mat, cohort)
    return get_topk_mean_std(sim, topk)

def score_norm(score, mean_e, std_e, mean_t, std_t, mode='snorm'):
    if mode == 'snorm':
        score_e = (score - mean_e.unsqueeze(1)) / std_e.unsqueeze(1)
        score_t = (score - mean_t.unsqueeze(0)) / std_t.unsqueeze(0)
        return (score_e + score_t) / 2
    elif mode == 'znorm':
        score_e = (score - mean_e.unsqueeze(1)) / std_e.unsqueeze(1)
        return score_e 
    elif mode == 'tnorm':
        score_t = (score - mean_t.unsqueeze(0)) / std_t.unsqueeze(0)
        return score_t
    else:
        raise(f'invalid score normalization mode: {mode}')

def get_score(rank: torch.Tensor, weight, cnt, pre):
    s = 0
    f = 0
    w = sorted([k for k in weight.values()], reverse=True)
    for i, (c, p) in enumerate(zip(cnt, pre)):
        for j in range(p, p+c):
            s += weight.get(rank[i].tolist().index(j), 0)
        f += sum(w[:c])
    return s / len(cnt), f / len(cnt)


if __name__ == '__main__':
    args = get_args()
    cnt, pre = load_cnt(args.cnt)
    weight = load_weight(args.weight)

    assert args.mode in ['cos', 'plda', 'cos+plda'], 'only support <cos> or <plda> for <mode> option'
    score_cos, score_plda = None, None
    if 'cos' in args.mode:
        assert len(args.enroll) == len(args.test)
        scores_cos = []
        for i, (en, te) in enumerate(zip(args.enroll, args.test)):
            mat_enroll = load_mat(en)
            mat_test = load_mat(te)
            score: torch.Tensor = compute_similarity_mat(mat_enroll, mat_test)
            if args.cohort_mean:
                cohort = load_cohort(args.cohort_mean[i])
                m_e, s_e = get_topk_mean_std(score, args.cohort_topk)
                m_t, s_t = compute_topk_mean_std(mat_test, cohort, args.cohort_topk)
                score = score_norm(score, m_e, s_e, m_t, s_t, args.score_norm_mode)
            score_n = norm(score, args.normalize)
            scores_cos.append(score_n)
        score_cos = sum(scores_cos)
        _, rank = score_cos.sort(descending=True)
        assert len(mat_enroll) == len(cnt)
    elif 'plda' in args.mode:
        scores_plda = []
        for i, f in enumerate(args.fscore):
            score: torch.Tensor = load_plda_score(f)
            if args.plda_testnorm:
                score_tn = load_plda_score(args.plda_testnorm[i])
                m_e, s_e = get_topk_mean_std(score, args.cohort_topk)
                m_t, s_t = get_topk_mean_std(score_tn, args.cohort_topk)
                score = score_norm(score, m_e, s_e, m_t, s_t, args.score_norm_mode)
            scores_plda.append(norm(score, args.normalize))
        score_plda = sum(scores_plda)
        _, rank = score_plda.sort(descending=True)
    score, score_full = get_score(rank, weight, cnt, pre)
    print(f'{score:.3f}/{score_full:.3f}')

    if score_cos is not None and score_plda is not None:
        score_fuse = (score_cos + score_plda) / 2
        _, rank = score_fuse.sort(descending=True)
        score, score_full = get_score(rank, weight, cnt, pre)
        print(f'{score:.3f}/{score_full:.3f}')
