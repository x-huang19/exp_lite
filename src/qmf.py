import pickle
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import kaldiio
from tqdm import tqdm
from numpy.linalg import norm
from sklearn.linear_model import LogisticRegression as LR

from src.eval import compute_similarity_mat

load_embedding = lambda scp: {
    utt: vec for utt, vec in kaldiio.ReadHelper(f'scp:{scp}')
}

load_utt2dur = lambda f: {
    utt: float(dur) for utt, dur in 
        [line.strip().split() for line in open(f)]
}

def save_utt2mag(utt2vec, futt2mag):
    if not Path(futt2mag).exists():
        utt2mag = {}
        for utt, vec in utt2vec.items():
            if len(vec.shape) == 2:
                mag = np.mean(np.sqrt(np.sum(np.power(vec, 2), axis=1))).item()
            elif len(vec.shape) == 1:
                mag = np.sqrt(np.sum(np.power(vec, 2))).item()
            utt2mag[utt] = mag
        torch.save(utt2mag, futt2mag)

def process_cohort_embedding(utt2vec):
    spk2vecs = {spk.split('/')[0]: [] for spk in utt2vec}
    for utt, vec in utt2vec.items():
        spk = utt.split('/')[0]
        spk2vecs[spk].append(vec)
    spk2center = {}
    for spk, vecs in spk2vecs.items():
        center = sum(vecs) / len(vecs)
        spk2center[spk] = center / norm(center)
    return spk2center

def process_test_embedding(utt2vec: dict):
    utt2vec = {
        utt: vec / norm(vec, axis=-1, keepdims=True) 
        for utt, vec in utt2vec.items()
    }
    return utt2vec

def matrixing_spk2vec(spk2vec, fspk2idx=None):
    spk2idx = {}
    vecs = []
    for idx, (spk, vec) in enumerate(spk2vec.items()):
        spk2idx[spk] = idx
        vecs.append(vec)
    if fspk2idx is not None:
        torch.save(spk2idx, fspk2idx)
    return spk2idx, np.concatenate(vecs)

def get_sim_mat(test_mat, cohort_mat, fsim_mat: None):
    sim_mat = compute_similarity_mat(test_mat, cohort_mat)
    sim_mat, _ = torch.from_numpy(sim_mat).sort(descending=True)
    if fsim_mat is not None:
        torch.save(sim_mat[:, :1000], fsim_mat)
    return sim_mat

def get_topk_mat(score_mat: torch.Tensor, topk, type):
    topk_mat = score_mat[:, :topk]
    if type == 1:
        # full - full
        pass
    elif type == 2:
        # 4x10 - full
        topk_mat = topk_mat.reshape(-1, 10, topk)
    topk_s, topk_m = torch.std_mean(topk_mat, dim=-1)
    return topk_m, topk_s

def do_norm(score_ori, score_norm, spk2idx, topk_m, topk_s, type: str):
    if Path(score_norm).exists():
        return
    with open(score_ori, 'r') as fori, \
        open(score_norm, 'w') as fnorm:
        for line in tqdm(fori, miniters=10000):
            p = line.strip().split()
            if len(p) == 3:
                enroll, test, score = p
            else:
                enroll, test, flag, score = p 
            score = float(score)
            enroll_idx, test_idx = spk2idx[enroll], spk2idx[test]
            if type.startswith('asnorm'):
                m = topk_m[[enroll_idx, test_idx]]
                s = topk_s[[enroll_idx, test_idx]]
                if type == 'asnorm':
                    score_norm = (score - m) / s
                else:
                    score_norm = score - m
            else:
                raise ValueError(f'invalid norm type: {type}')
            score_norm = score_norm.mean().item()
            if len(p) == 3:
                fnorm.write(f'{enroll} {test} {score_norm}\n')
            else:
                fnorm.write(f'{enroll} {test} {flag} {score_norm}\n')

def qmf_norm_stage(fcohort_scp, ftest_scp, ftrials, fscore, fscore_norm, fspk2idx, fsim_mat, topk, topk_type, norm_type, futt2mag):
    pairs = [line.strip().split()[:2] for line in open(ftrials)]
    utts = set()
    for pair in pairs:
        utts.update(pair)
    if Path(fspk2idx).exists():
        print('norm_stage: load spk2idx,', end=' ', flush=True)
        spk2idx = torch.load(fspk2idx)
    else:
        print('norm_stage: load data and preprocess,', end=' ', flush=True)
        cohort_embedding = load_embedding(fcohort_scp)
        cohort_spk2vec = process_cohort_embedding(cohort_embedding)
        _, cohort_mat = matrixing_spk2vec(cohort_spk2vec)
        test_embedding = load_embedding(ftest_scp)
        test_embedding = {utt: test_embedding[utt] for utt in utts}
        save_utt2mag(test_embedding, futt2mag)
        test_spk2vec = process_test_embedding(test_embedding)
        spk2idx, test_mat = matrixing_spk2vec(test_spk2vec, fspk2idx)

    if Path(fsim_mat).exists():
        print('load sim mat,', end=' ', flush=True)
        sim_mat = torch.load(fsim_mat)
    else:
        print('get sim mat', end=' ', flush=True)
        sim_mat = get_sim_mat(test_mat, cohort_mat, fsim_mat)

    print('get topk and do norm', flush=True)
    topk_m, topk_s = get_topk_mat(sim_mat, topk, topk_type)
    if not Path(fscore_norm).exists():
        do_norm(fscore, fscore_norm, spk2idx, topk_m, topk_s, norm_type)
    return spk2idx, topk_m, topk_s

def cat_q(score, x, utt2dur, utt2com, utt2mag):
    ts = []
    clip_dur = 20
    if utt2dur is not None:
        # x_e = np.clip(np.log(np.array([utt2dur[utt] for utt in score['enroll']])), None, clip_dur)
        # x_t = np.clip(np.log(np.array([utt2dur[utt] for utt in score['test']])), None, clip_dur)
        x_e = np.clip(np.array([utt2dur[utt] for utt in score['enroll']]), None, clip_dur)
        x_t = np.clip(np.array([utt2dur[utt] for utt in score['test']]), None, clip_dur)
        ts.append(np.array([i if i <= j else j for i, j in zip(x_e, x_t)]))

    if utt2com is not None:
        # x_e = np.log(np.array([utt2com[utt] for utt in score['enroll']]))
        # x_t = np.log(np.array([utt2com[utt] for utt in score['test']]))
        x_e = np.array([utt2com[utt] for utt in score['enroll']])
        x_t = np.array([utt2com[utt] for utt in score['test']])
        ts.append(np.array([i if i <= j else j for i, j in zip(x_e, x_t)]))

    if utt2mag is not None:
        # x_e = np.log(np.array([utt2mag[utt] for utt in score['enroll']]))
        # x_t = np.log(np.array([utt2mag[utt] for utt in score['test']]))
        x_e = np.array([utt2mag[utt] for utt in score['enroll']])
        x_t = np.array([utt2mag[utt] for utt in score['test']])
        ts.append(np.array([i if i <= j else j for i, j in zip(x_e, x_t)]))

    return np.stack([x] + ts).T

def qmf_train_stage(fscore, utt2dur, utt2norm_mean, utt2mag, fmodel):
    score = pd.read_csv(
            fscore, sep=' ', header=None, 
            names=['enroll', 'test', 'flag', 'score']
    )
    x = score['score'].to_numpy()
    y = score['flag'].to_numpy()
    x = cat_q(score, x, utt2dur, utt2norm_mean, utt2mag)
    if Path(fmodel).exists():
        model = pickle.load(open(fmodel, 'rb'))
    else:
        model = LR(class_weight={1:1, 0:19})
        model.fit(x, y)
        pickle.dump(model, open(fmodel, 'wb'))
    if not Path(f'{fscore}_qmf').exists():
        x_ = model.decision_function(x)
        score['score'] = x_
        score.to_csv(f'{fscore}_qmf', sep=' ', header=None, index=False)
    return model

def qmf_eval_stage(fscore, utt2dur, utt2norm_mean, utt2mag, model: LR):
    if not Path(f'{fscore}_qmf').exists():
        line_len = len(open(fscore).readline().strip().split())
        if line_len == 4:
            names=['enroll', 'test', 'flag', 'score']
        elif line_len == 3:
            names=['enroll', 'test', 'score']
        score = pd.read_csv(
            fscore, sep=' ', header=None, 
            names=names
        )
        x = score['score'].to_numpy()
        x = cat_q(score, x, utt2dur, utt2norm_mean, utt2mag)
        score['score'] = model.decision_function(x)
        score.to_csv(f'{fscore}_qmf', sep=' ', header=None, index=False)

def qmf_pipeline(
    ftrain_scp, fdev_scp, feval_scp,
    ftrials_dev, ftrials_eval,
    fscore_dev, fscore_eval, 
    fspk2idx_dev, fspk2idx_eval,
    fsim_mat_dev, fsim_mat_eval, 
    topk, topk_type, norm_type, 
    futt2dur_dev, futt2dur_eval, 
    futt2mag_dev, futt2mag_eval, 
    fqmf_model
):
    fscore_dev_norm = f'{fscore_dev}_norm{topk}' 
    fscore_eval_norm = f'{fscore_eval}_norm{topk}'
    if not (Path(fscore_dev_norm).exists() and 
        Path(fqmf_model).exists()
    ):
        print('qmf norm stage: dev', flush=True)
        utt2idx_dev, topk_m_dev, topk_s_dev = qmf_norm_stage(
            ftrain_scp, fdev_scp, ftrials_dev, 
            fscore_dev, fscore_dev_norm, 
            fspk2idx_dev, fsim_mat_dev, 
            topk, topk_type, norm_type, 
            futt2mag_dev
        )
        print('qmf train stage', flush=True)
        utt2dur_dev = load_utt2dur(futt2dur_dev)
        utt2norm_mean_dev = {
            utt: topk_m_dev[idx].mean().numpy()
            for utt, idx in utt2idx_dev.items()
        }
        utt2mag_dev = torch.load(futt2mag_dev)
        model = qmf_train_stage(
            fscore_dev_norm, utt2dur_dev, 
            utt2norm_mean_dev, utt2mag_dev, fqmf_model
        )
    if not (Path(fscore_eval_norm).exists() and 
        Path(f'{fscore_eval_norm}_qmf').exists()
    ):
        print('qmf norm stage: eval', flush=True)
        utt2idx_eval, topk_m_eval, topk_s_eval = qmf_norm_stage(ftrain_scp, feval_scp, ftrials_eval, fscore_eval, fscore_eval_norm, fspk2idx_eval, fsim_mat_eval, topk, topk_type, norm_type, futt2mag_eval)
        print('qmf eval stage', flush=True)
        utt2dur_eval = load_utt2dur(futt2dur_eval)
        utt2norm_mean_eval = {
            utt: topk_m_eval[idx].mean().numpy()
            for utt, idx in utt2idx_eval.items()
        }
        utt2mag_eval = torch.load(futt2mag_eval)
        qmf_eval_stage(
            fscore_eval_norm, utt2dur_eval, 
            utt2norm_mean_eval, utt2mag_eval, 
            model
        )

# def fusion