import random
from pathlib import Path
from time import time

import kaldiio
import numpy as np
from hydra import main
from matplotlib import pyplot as plt
from omegaconf import DictConfig
from sklearn.manifold import TSNE

from src.utils import load_utt2spk

def load_data(cfg: DictConfig):
    utt2spk = load_utt2spk(cfg.utt2spk) \
        if Path(cfg.utt2spk).exists() else None
    spk2vecs = {}
    if not Path(cfg.embedding).exists():
        raise ValueError(f'embedding file {cfg.embedding} not exists')
    for utt, vec in kaldiio.ReadHelper(f'scp:{cfg.embedding}'):
        spk = utt2spk[utt] if utt2spk is not None \
            else utt.split('/')[0]
        if spk not in spk2vecs:
            spk2vecs[spk] = []
        spk2vecs[spk].append(vec)
    return spk2vecs

def sample_data(cfg, spk2vecs):
    spk2idx = random.sample(
        [[spk, idx] for spk, idx in zip(
            spk2vecs.keys(), 
            range(len(spk2vecs))
        )],
        cfg.spknum)
    x = []
    y = []
    for spk, idx in spk2idx:
        vecs = spk2vecs[spk]
        if cfg.utt_per_spk > 0:
            x += vecs[:cfg.utt_per_spk]
        y += [idx] * len(vecs[:cfg.utt_per_spk])
    x = np.concatenate(x)
    y = np.stack(y)
    return x, y

def plot_embedding(data, label, title):
    x_min, x_max = np.min(data, 0), np.max(data, 0)
    data = (data - x_min) / (x_max - x_min)
    
    fig = plt.figure()
    plt.scatter(data[:,0], data[:,1], c=label, cmap='viridis')
    plt.savefig(title)

@main(config_path='config', config_name='tsne')
def main(cfg: DictConfig):
    t1 = time()
    spk2vecs = load_data(cfg)
    x, y = sample_data(cfg, spk2vecs)
    x_e = TSNE().fit_transform(x)
    fig = plot_embedding(x_e, y, cfg.fig_name)
    print(f'finish t-SNE, cost {time()-t1:.3f}s')

if __name__ == '__main__':
    main()