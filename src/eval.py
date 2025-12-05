from dataclasses import dataclass
import os
import numpy as np

# import pandas as pd
import kaldiio
import torch
from tqdm import tqdm
from numpy.linalg import norm as np_norm
from torch.linalg import norm as torch_norm
from src.utils import calc_eer, calc_minDCF


def cosine_similarity(x, y):
    if isinstance(x, np.ndarray):
        return ((x @ y.T) / (np_norm(x, axis=-1) * np_norm(y, axis=-1))).item()
    elif isinstance(x, torch.Tensor):
        return ((x @ y.T) / (torch_norm(x, axis=-1) * torch_norm(y, axis=-1))).item()
    else:
        raise TypeError(f'input type should be either array or tensor, but got {type(x)}')

def compute_similarity_mat(x, y):
    if isinstance(x, np.ndarray):
        return x @ y.T / (np_norm(x, axis=-1, keepdims=True) * np_norm(y, axis=-1, keepdims=True).T)
    elif isinstance(x, torch.Tensor):
        return x @ y.T / (torch_norm(x, axis=-1, keepdim=True) * torch_norm(y, axis=-1, keepdim=True).T)
    else:
        raise TypeError(f'input type should be either array or tensor, but got {type(x)}')

def euclidean_distance(x, y):
    return -np_norm(x/np_norm(x) - y/np_norm(y), axis=-1).item()
    
def euclidean_distance_mat(x, y):
    # return np.sqrt(np.sum(np.power(np.expand_dims(x, 1)-np.expand_dims(y, 0), 2), axis=-1))    assert isinstance(x, np.ndarray) and x.ndim == 2
    assert isinstance(y, np.ndarray) and y.ndim == 2
    assert x.shape[1] == y.shape[1]
    x_square = np.expand_dims(np.einsum('ij,ij->i', x, x), axis=1)
    if x is y:
        y_square = x_square.T
    else:
        y_square = np.expand_dims(np.einsum('ij,ij->i', y, y), axis=0)
    distances = np.dot(x, y.T)
    # use inplace operation to accelerate
    distances *= -2
    distances += x_square
    distances += y_square
    # result maybe less than 0 due to floating point rounding errors.
    np.maximum(distances, 0, distances)
    if x is y:
        # Ensure that distances between vectors and themselves are set to 0.0.
        # This may not be the case due to floating point rounding errors.
        distances.flat[::distances.shape[0] + 1] = 0.0
    np.sqrt(distances, distances)
    return -distances

def sv_eval(embedding, trials, fscore, distance='cosine'):
    if distance == 'cosine':
        dist = cosine_similarity
    elif distance == 'euclidean':
        dist = euclidean_distance
    else:
        raise ValueError(f'invalid distance {distance}')

    utt2vec = {}
    with kaldiio.ReadHelper(f'scp:{embedding}') as reader:
        for utt, vec in reader:
            utt2vec[utt] = vec
    
    if_compute_eer = True
    scores = []
    flags = []
    with open(trials) as fr, open(fscore, 'w') as fw:
        for line in tqdm(fr):
            p = line.strip().split()
            if len(p) == 2:
                enroll, test = p
                score = dist(utt2vec[enroll], utt2vec[test])
                scores.append(score)
                fw.write(f'{enroll} {test} {score}\n')
                if_compute_eer = False
            elif len(p) == 3:
                enroll, test, flag = p
                score = dist(utt2vec[enroll], utt2vec[test])
                scores.append(score)
                flag = 1 if flag == '1' else 0
                flags.append(flag)
                fw.write(f'{enroll} {test} {flag} {score}\n')
            else:
                raise ValueError(f'{p}')
    
    return if_compute_eer

def compute_eer(fscore, p_tar):
    lines = [line.strip() for line in open(fscore)]
    scores = []
    flags = []
    for line in lines:
        enroll, test, flag, dist = line.split()
        scores.append(float(dist))
        flags.append(int(flag))
    eer, threshe = calc_eer(scores, flags)
    min_dcf, thresh = calc_minDCF(scores, flags, 1, 1, p_tar)
    res1 = f'EER\tDCF{str(p_tar)}\tth_eer\tth_dcf'
    res2 = f'{eer*100:.3f}%\t{min_dcf:.5f}\t{threshe:.5f}\t{thresh:.5f}'
    print(f'{res1}\n{res2}')
    return f'{res1}\n{res2}\n'

def sv_eval_mat(embedding, trials, fscore):

    utt2mat = {}
    with kaldiio.ReadHelper(f'scp:{embedding}') as reader:
        for utt, mat in reader:
            utt2mat[utt] = mat
    
    if_compute_eer = True
    scores = []
    flags = []
    with open(trials) as fr, open(fscore, 'w') as fw:
        for line in tqdm(fr):
            p = line.strip().split()
            if len(p) == 2:
                enroll, test = p
                score = compute_similarity_mat(utt2mat[enroll], utt2mat[test]).mean()
                scores.append(score)
                fw.write(f'{enroll} {test} {score}\n')
                if_compute_eer = False
            elif len(p) == 3:
                enroll, test, flag = p
                score = compute_similarity_mat(utt2mat[enroll], utt2mat[test]).mean()
                scores.append(score)
                flag = 1 if flag == '1' else 0
                flags.append(flag)
                fw.write(f'{enroll} {test} {flag} {score}\n')
            else:
                raise ValueError(f'{p}')
    
    # if if_compute_eer:
    #     eer, thresh = calc_eer(scores, flags)
    #     print(f'eer={eer:.5f}, thresh={thresh:.5f}')
    #     min_dcf, thresh = calc_minDCF(scores, flags, 1, 1, 0.01)
    #     print(f'minDCF(0.01)={min_dcf:.5f}, thresh={thresh:.5f}')
    return if_compute_eer

# cnsrc 2022 sr eval

# def pd_sort(fileName, top_N, outfile):
#     header = ['spk-id', 'utt-id', 'scores']
#     df = pd.read_csv(fileName, sep='\s+', names=header)
#     df = df.groupby('spk-id').apply(lambda x:x.nlargest(int(top_N),'scores'))
#     # print(df)

#     # write to outfile
#     with open(outfile, 'w') as f:
#         old_spk = ' '
#         for index, row in df.iterrows():
#             spk = row['spk-id']
#             if old_spk == ' ':
#                 old_spk = spk
#                 f.write(spk)
#             elif old_spk != spk:
#                 old_spk = spk
#                 f.write('\n' + spk)
#             f.write(' ' + row['utt-id'])

# Load metadata
def load_meta_map(metadata_dir):
    enroll_meta_path = os.path.join(metadata_dir, 'enroll.meta')
    enroll_meta = open(enroll_meta_path, 'r')
    enroll_meta_map = {}
    for line in enroll_meta.readlines():
        lst = line.strip().split(' ')
        utt_id = os.path.basename(lst[0]).rstrip('.wav')
        enroll_meta_map[utt_id] = lst[1]
    enroll_meta.close()

    test_meta_path = os.path.join(metadata_dir, 'test.meta')
    test_meta = open(test_meta_path, 'r')
    test_meta_map = {}
    test_lst = []
    for line in test_meta.readlines():
        lst = line.strip().split(' ')
        utt_id = os.path.basename(lst[0]).rstrip('.wav')
        test_meta_map[utt_id] = lst[1]
        test_lst.append(utt_id)
    test_meta.close()

    return enroll_meta_map, test_meta_map, test_lst

def transfer_sr_format(input_sr_path, metadata_dir, output_sr_path):
    enroll_meta_map, test_meta_map, test_lst = load_meta_map(metadata_dir)

    f = open(input_sr_path, 'r')
    input_lines = f.readlines()
    f.close()

    f = open(output_sr_path, 'w')
    for line in input_lines:
        lst = line.strip().split(' ')
        enroll_utt_id = os.path.basename(lst[0]).rstrip('.wav')
        enroll_meta_id = enroll_meta_map[enroll_utt_id]
        f.write("{}".format(enroll_meta_id))
        for i in range(1, len(lst)):
            test_utt_id = os.path.basename(lst[i]).rstrip('.wav')
            if test_utt_id in test_lst:
                test_meta_id = test_meta_map[test_utt_id]
            else:
                test_meta_id = test_utt_id
            f.write(" {}".format(test_meta_id))
        f.write('\n')
    f.close()

# Compute mAP
def cal_mAP(input_sr_path):
    f = open(input_sr_path, 'r')
    lines = f.readlines()
    f.close()

    avg_mAP = 0.0
    num_spk = 0
    for line in lines:
        num_spk += 1
        lst = line.strip().split(' ')
        spk_id = lst[0].split('-')[0]
        spk_mAP = 0.0
        target_num = 0
        for i in range(1, len(lst)):
            utt_id = lst[i].split('-')[0]
            if utt_id == spk_id:
                target_num += 1
            spk_mAP += target_num/i
        spk_mAP /= len(lst)-1
        # print("{} {}".format(spk_id, str(spk_mAP)))
        avg_mAP += spk_mAP

    avg_mAP /= num_spk
    print("mAP = %.3f"%avg_mAP)

@dataclass
class ScoreNormConfig:
    norm_train_embedding: str
    norm_train_sep: str
    norm_train_seg_id: int
    norm_train_type: str # full 4x10
    norm_eval_embedding: str
    norm_eval_type: str # full 4x10
    norm_eval_score_ori: str
    norm_eval_score_norm: str
    norm_topk: int
    norm_dist: str
    norm_method: str # asnorm asnorm-novar

class ScoreNorm:
    def __init__(
        self,
        cfg: ScoreNormConfig
    ):
        self.cfg = cfg
        # self.

def score_norm(
    ftrain_embedding,
    feval_embedding,
    feval_score_ori, 
    feval_score_norm,
    topk,
    dist
):
    # load train embedding
    print('load train set embedding')
    spk2vecs_train = {}
    with kaldiio.ReadHelper(f'scp:{ftrain_embedding}') as reader:
        for utt, vec in reader:
            spk = utt.split('/')[0]
            if spk not in spk2vecs_train:
                spk2vecs_train[spk] = []
            spk2vecs_train[spk].append(vec)
    # compute trainset speaker-wise center as cohort embedding
    print('compute train spk center')
    spk2center = {}
    for spk, vecs in spk2vecs_train.items():
        center = sum(vecs) / len(vecs)
        spk2center[spk] = center / np_norm(center)
    # matrixing cohort
    spk2idx = {}
    centers = []
    for idx, (spk, center) in enumerate(spk2center.items()):
        spk2idx[spk] = idx
        centers.append(center)
    centers = np.concatenate(centers) # (M, E)

    # load eval embedding
    print('load eval embedding')
    utt2vec_eval = {}
    with kaldiio.ReadHelper(f'scp:{feval_embedding}') as reader:
        for utt, vec in reader:
            utt2vec_eval[utt] = vec/np_norm(vec)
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
    dist_func = compute_similarity_mat if dist == 'cosine' else euclidean_distance_mat
    score_mat = dist_func(evals, centers) # (N, M)
    topk, _ = torch.from_numpy(score_mat).topk(topk, sorted=False) # (N, topk)

    # topk_ind = np.argpartition(score_mat, topk, axis=-1)
    # topk = np.take_along_axis(score_mat, topk_ind, axis=-1)
    topk_s, topk_m = torch.std_mean(topk, dim=1) # (N, ), (N, )
    torch.save({'std': topk_s, 'mean': topk_m}, 'std_mean.pt')
    # load eval score
    print('load eval ori score and write normed score')
    with open(feval_score_ori, 'r') as fori, \
         open(feval_score_norm, 'w') as fnorm:
        for line in tqdm(fori, miniters=10000):
            p = line.strip().split()
            if len(p) == 3:
                enroll, test, score = p
            else:
                enroll, test, flag, score = p 
            score = float(score)
            enroll_idx, test_idx = utt2idx[enroll], utt2idx[test]
            score_norm = ((score-topk_m[[enroll_idx, test_idx]]) / 
                topk_s[[enroll_idx, test_idx]]).mean().item()
            if len(p) == 3:
                fnorm.write(f'{enroll} {test} {score_norm}\n')
            else:
                fnorm.write(f'{enroll} {test} {flag} {score_norm}\n')

def score_norm_mat(
    ftrain_embedding,
    feval_embedding,
    feval_score_ori, 
    feval_score_norm,
    topk,
    dist,
    topk_save_path=None
):
    # load train embedding
    print('load train set embedding')
    spk2vecs_train = {}
    with kaldiio.ReadHelper(f'scp:{ftrain_embedding}') as reader:
        for utt, vec in reader:
            spk = utt.split('/')[0]
            if spk not in spk2vecs_train:
                spk2vecs_train[spk] = []
            spk2vecs_train[spk].append(vec)
    # compute trainset speaker-wise center as cohort embedding
    print('compute train spk center')
    spk2center = {}
    for spk, vecs in spk2vecs_train.items():
        center = sum(vecs) / len(vecs)
        spk2center[spk] = center / np_norm(center)
    # matrixing cohort
    spk2idx = {}
    centers = []
    for idx, (spk, center) in enumerate(spk2center.items()):
        spk2idx[spk] = idx
        centers.append(center)
    centers = np.concatenate(centers) # (M, E)

    # load eval embedding
    print('load eval embedding')
    utt2vec_eval = {}
    with kaldiio.ReadHelper(f'scp:{feval_embedding}') as reader:
        for utt, vec in reader:
            utt2vec_eval[utt] = vec / np_norm(vec, axis=-1, keepdims=True)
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
    topk_mat = topk_mat.reshape(-1, 10, topk)
    # topk_ind = np.argpartition(score_mat, topk, axis=-1)
    # topk = np.take_along_axis(score_mat, topk_ind, axis=-1)
    topk_s, topk_m = torch.std_mean(topk_mat, dim=2) # (N, ), (N, )
    # load eval score
    print('load eval ori score and write normed score')
    with open(feval_score_ori, 'r') as fori, \
         open(feval_score_norm, 'w') as fnorm:
        for line in tqdm(fori, miniters=10000):
            p = line.strip().split()
            if len(p) == 3:
                enroll, test, score = p
            else:
                enroll, test, flag, score = p 
            score = float(score)
            enroll_idx, test_idx = utt2idx[enroll], utt2idx[test]
            # score_norm = ((score-topk_m[[enroll_idx, test_idx]]) / 
            #     topk_s[[enroll_idx, test_idx]]).mean().item()
            score_norm = (score-topk_m[[enroll_idx, test_idx]]).mean().item()
            if len(p) == 3:
                fnorm.write(f'{enroll} {test} {score_norm}\n')
            else:
                fnorm.write(f'{enroll} {test} {flag} {score_norm}\n')

def score_norm_mat2(
    ftrain_embedding,
    feval_embedding,
    feval_score_ori, 
    feval_score_norm,
    topk,
    dist
):
    # load train embedding
    print('load train set embedding')
    spk2vecs_train = {}
    with kaldiio.ReadHelper(f'scp:{ftrain_embedding}') as reader:
        for utt, vec in reader:
            spk = utt.split('/')[0]
            if spk not in spk2vecs_train:
                spk2vecs_train[spk] = []
            spk2vecs_train[spk].append(vec)
    # compute trainset speaker-wise center as cohort embedding
    print('compute train spk center')
    spk2center = {}
    for spk, vecs in spk2vecs_train.items():
        center = sum(vecs) / len(vecs)
        spk2center[spk] = center / np_norm(center, axis=-1, keepdims=True)
    # matrixing cohort
    spk2idx = {}
    centers = []
    for idx, (spk, center) in enumerate(spk2center.items()):
        spk2idx[spk] = idx
        centers.append(center)
    centers = np.concatenate(centers) # (Mx10, E)

    # load eval embedding
    print('load eval embedding')
    utt2vec_eval = {}
    with kaldiio.ReadHelper(f'scp:{feval_embedding}') as reader:
        for utt, vec in reader:
            utt2vec_eval[utt] = vec / np_norm(vec, axis=-1, keepdims=True)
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
    topk_mat = topk_mat.reshape(-1, 100, topk)
    topk_s, topk_m = torch.std_mean(topk_mat, dim=2) # (N, ), (N, )
    # load eval score
    print('load eval ori score and write normed score')
    with open(feval_score_ori, 'r') as fori, \
         open(feval_score_norm, 'w') as fnorm:
        for line in tqdm(fori, miniters=10000):
            p = line.strip().split()
            if len(p) == 3:
                enroll, test, score = p
            else:
                enroll, test, flag, score = p 
            score = float(score)
            enroll_idx, test_idx = utt2idx[enroll], utt2idx[test]
            score_norm = ((score-topk_m[[enroll_idx, test_idx]]) / 
                topk_s[[enroll_idx, test_idx]]).mean().item()
            if len(p) == 3:
                fnorm.write(f'{enroll} {test} {score_norm}\n')
            else:
                fnorm.write(f'{enroll} {test} {flag} {score_norm}\n')