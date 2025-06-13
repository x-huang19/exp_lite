import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import kaldiio
from sklearn.linear_model import LogisticRegression as LR
from pathlib import Path
from numpy.linalg import norm

from src.eval import compute_similarity_mat, euclidean_distance_mat

def gen_qmf_dev_trials(fspk2wav, fwav2dur, subset_num, pos_num, neg_num, ftrials):
    lines = [line.strip().split() for line in open(fspk2wav)]
    spk2wav_all = {}
    for spk, wav in lines:
        if spk not in spk2wav_all:
            spk2wav_all[spk] = []
        *_, tspk, rec, utt = wav.split('/')
        spk2wav_all[spk].append(f'{tspk}/{rec}/{utt}')
    
    lines = [line.strip().split() for line in open(fwav2dur)]
    wav2dur = {wav: float(dur) for wav, dur in lines}
    
    spk_subset = random.sample(list(spk2wav_all.keys()), subset_num)
    spk2wav = {}
    for spk in spk_subset:
        spk2wav[spk] = spk2wav_all[spk]
    spk2wav_short = {}
    spk2wav_long = {}
    for spk, wavs in spk2wav.items():
        spk2wav_short[spk] = []
        spk2wav_long[spk] = []
        for wav in wavs:
            if wav2dur[wav] <= 6:
                spk2wav_short[spk].append(wav)
            else:
                spk2wav_long[spk].append(wav)
        if len(spk2wav_short[spk]) <= 2 or len(spk2wav_long[spk]) <= 2:
            spk2wav_short.pop(spk)
            spk2wav_long.pop(spk)
            spk2wav.pop(spk)
    # print(len(spk2wav), len(spk2wav_short), len(spk2wav_long), [len(spk2wav[i]) for i in spk2wav])
    # trials = set()
    # while len(trials) < pos_num:
    #     spk = random.choice(list(spk2wav.keys()))
    #     enroll, test = random.sample(spk2wav[spk], 2)
    #     if f'{enroll} {test} 1' not in trials:
    #         trials.add(f'{enroll} {test} 1')
    # while len(trials) - pos_num < neg_num:
    #     spk1, spk2 = random.sample(list(spk2wav.keys()), 2)
    #     enroll = random.choice(spk2wav[spk1])
    #     test = random.choice(spk2wav[spk2])
    #     if f'{enroll} {test} 0' not in trials:
    #         trials.add(f'{enroll} {test} 0')
    # with open(ftrials, 'w') as ft:
    #     for pair in trials:
    #         ft.write(f'{pair}\n')

    trials_ss = set()
    while len(trials_ss) < pos_num[0]:
        spk = random.choice(list(spk2wav_short.keys()))
        enroll, test = random.sample(spk2wav_short[spk], 2)
        if f'{enroll} {test} 1' not in trials_ss:
            trials_ss.add(f'{enroll} {test} 1')
    while len(trials_ss) - pos_num[0] < neg_num[0]:
        spk1, spk2 = random.sample(list(spk2wav_short.keys()), 2)
        enroll = random.choice(spk2wav_short[spk1])
        test = random.choice(spk2wav_short[spk2])
        if f'{enroll} {test} 0' not in trials_ss:
            trials_ss.add(f'{enroll} {test} 0')
    trials_sl = set()
    while len(trials_sl) < pos_num[1]:
        spk = random.choice(list(spk2wav.keys()))
        enroll = random.choice(spk2wav_short[spk])
        test = random.choice(spk2wav_long[spk])
        if f'{enroll} {test} 1' not in trials_sl:
            trials_sl.add(f'{enroll} {test} 1')
    while len(trials_sl) - pos_num[1] < neg_num[1]:
        spk1, spk2 = random.sample(list(spk2wav_short.keys()), 2)
        enroll = random.choice(spk2wav_short[spk1])
        test = random.choice(spk2wav_long[spk2])
        if f'{enroll} {test} 0' not in trials_sl:
            trials_sl.add(f'{enroll} {test} 0')
    trials_ll = set()
    while len(trials_ll) < pos_num[2]:
        spk = random.choice(list(spk2wav_long.keys()))
        enroll, test = random.sample(spk2wav_long[spk], 2)
        if f'{enroll} {test} 1' not in trials_ll:
            trials_ll.add(f'{enroll} {test} 1')
    while len(trials_ll) - pos_num[2] < neg_num[2]:
        spk1, spk2 = random.sample(list(spk2wav_long.keys()), 2)
        enroll = random.choice(spk2wav_long[spk1])
        test = random.choice(spk2wav_long[spk2])
        if f'{enroll} {test} 0' not in trials_ll:
            trials_ll.add(f'{enroll} {test} 0')

    trials = trials_ss.union(trials_sl).union(trials_ll)
    with open(ftrials, 'w') as ft:
        for pair in trials:
            ft.write(f'{pair}\n')
    return spk_subset, trials

def get_duration(wav2dur):
    utt2dur = {}
    lines = [line.strip().split() for line in open(wav2dur)]
    utt2dur = {utt: float(dur) for utt, dur in lines}
    return utt2dur

def cal_asnorm_std_mean(fembedding, dev_spk, trials, topk, dist, save_path):
    # load train embedding
    print('load train set embedding')
    spk2vecs_train = {}
    with kaldiio.ReadHelper(f'scp:{fembedding}') as reader:
        for utt, vec in reader:
            spk = utt.split('/')[0]
            if f'vox2dev_{spk}' in dev_spk: 
                continue
            if spk not in spk2vecs_train:
                spk2vecs_train[spk] = []
            # spk2vecs_train[spk].append(vec)
            spk2vecs_train[spk].append(np.mean(vec, axis=0))
    # compute trainset speaker-wise center as cohort embedding
    print('compute train spk center')
    spk2center = {}
    for spk, vecs in spk2vecs_train.items():
        center = sum(vecs) / len(vecs)
        spk2center[spk] = center / norm(center)
    # matrixing cohort
    spk2idx = {}
    centers = []
    for idx, (spk, center) in enumerate(spk2center.items()):
        spk2idx[spk] = idx
        centers.append(center)
    centers = np.stack(centers) # (M, E)

    # load eval embedding
    print('load eval embedding')
    utts = set()
    for i in trials:
        e, t, flag = i.strip().split()
        utts.add(e)
        utts.add(t)
    utt2vec_eval = {}
    reader = kaldiio.load_scp(f'{fembedding}')
    for utt in utts:
        utt2vec_eval[utt] = reader[utt] / norm(vec, axis=-1, keepdims=True)
    # matrixing eval
    utt2idx = {}
    evals = []
    for idx, (utt, vec) in enumerate(utt2vec_eval.items()):
        utt2idx[utt] = idx
        evals.append(vec)
    evals = np.concatenate(evals) # (N, E)
    # compute eval-cohort score
    print('compute eval-cohort similarity')
    print(evals.shape, centers.shape)
    # score_mat = compute_similarity_mat(evals, centers) # (N, M)
    dist_func = compute_similarity_mat if dist == 'cosine' else euclidean_distance_mat
    score_mat = dist_func(evals, centers) # (N, M)
    topk_mat, _ = torch.from_numpy(score_mat).topk(topk, sorted=False) # (N, topk)
    # topk_mat = topk_mat.reshape(-1, 10, topk)
    # topk_ind = np.argpartition(score_mat, topk, axis=-1)
    # topk = np.take_along_axis(score_mat, topk_ind, axis=-1)
    topk_s, topk_m = torch.std_mean(topk_mat, dim=1) # (N, ), (N, )
    # topk_s, topk_m = torch.std_mean(topk_mat, dim=2) # (N, ), (N, )
    with kaldiio.WriteHelper(f'ark,scp:{save_path}.ark,{save_path}.scp') as writer:
        for utt, idx in utt2idx.items():
            t = np.array([topk_m[idx], topk_s[idx]])
            writer(utt, t)

def get_asnorm_cohort_mean(fpt):
    utt2com = {}
    with kaldiio.ReadHelper(f'scp:{fpt}') as reader:
        for utt, ms in reader:
            utt2com[utt] = ms[0].item()
    return utt2com

def get_embedding_mag(fscp, utts):
    utt2mag = {}
    reader = kaldiio.load_scp(fscp)
    for utt in utts:
        embedding = reader[utt]
        if len(embedding.shape) == 2:
            mag = np.mean(np.sqrt(np.sum(np.power(embedding, 2), axis=1))).item()
            utt2mag[utt] = mag
        elif len(embedding.shape) == 1:
            mag = np.sqrt(np.sum(np.power(embedding, 2))).item()
            utt2mag[utt] = mag
    return utt2mag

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


def train_qmf(fscore, wav2dur=None, cohort_topk=None, embedding=None):
    score = pd.read_csv(
        fscore, sep=' ', header=None, 
        names=['enroll', 'test', 'flag', 'score']
    )
    utts = [utt for utt in score['enroll']] + [utt for utt in score['test']]
    x = score['score'].to_numpy()
    y = score['flag'].to_numpy()
    utt2dur = get_duration(wav2dur) if wav2dur is not None else None
    utt2com = get_asnorm_cohort_mean(cohort_topk) if cohort_topk is not None else None
    utt2mag = get_embedding_mag(embedding, utts) if embedding is not None else None
    x = cat_q(score, x, utt2dur, utt2com, utt2mag)

    model = LR(class_weight={1:1, 0:19}).fit(x, y)
    x_ = model.decision_function(x)
    score['score'] = x_
    score.to_csv(f'{fscore}_calib', sep=' ', header=None, index=False)
    return model


def predict_qmf(model, fscore, wav2dur=None, cohort_topk=None, embedding=None):
    if len(open(fscore).readline().strip().split()) == 4:
        score = pd.read_csv(
            fscore, sep=' ', header=None, 
            names=['enroll', 'test', 'flag', 'score']
        )
    elif len(open(fscore).readline().strip().split()) == 3:
        score = pd.read_csv(
            fscore, sep=' ', header=None, 
            names=['enroll', 'test', 'score']
        )  
    utts = [utt for utt in score['enroll']] + [utt for utt in score['test']]
    x = score['score'].to_numpy()
    utt2dur = get_duration(wav2dur) if wav2dur is not None else None
    utt2com = get_asnorm_cohort_mean(cohort_topk) if cohort_topk is not None else None
    utt2mag = get_embedding_mag(embedding, utts) if embedding is not None else None
    x = cat_q(score, x, utt2dur, utt2com, utt2mag)
    score['score'] = model.decision_function(x)
    score.to_csv(f'{fscore}_calib', sep=' ', header=None, index=False)

