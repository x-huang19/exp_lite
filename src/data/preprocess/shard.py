import json
import random
import subprocess
import multiprocessing
from typing import Set, Dict, List, Tuple, Optional
from pathlib import Path
from collections import defaultdict

import torch
import torchaudio
import webdataset as wds


def prepare_voxceleb_data(vox1_path: Path, vox2_path: Path):
    # into vox1_test vox1_dev vox2_dev
    # wav / spk_id / youtube / wav
    vox1_dev = vox1_path / 'dev' / 'wav'
    vox1_test = vox1_path / 'test' / 'wav'
    vox2_dev = vox2_path / 'dev' / 'wav'

    def get_data(folder: Path, dataset: str):
        data = {}
        for wav in folder.rglob('*.wav'):
            name = str(wav)
            prefix, spk, youtube, file = name.rsplit('/', maxsplit=3)
            if spk not in data:
                data[spk] = []
            data[spk].append((spk, f'{spk}/{youtube}/{file[:-4]}', dataset, wav))
        return data

    vox1_dev_data = get_data(vox1_dev, 'voxceleb1_dev')
    vox1_test_data = get_data(vox1_test, 'voxceleb1_test')
    vox2_dev_data = get_data(vox2_dev, 'voxceleb2_dev')
    return vox1_dev_data, vox1_test_data, vox2_dev_data

def prepare_cnceleb_data(cn1_path: Path, cn2_path: Path):
    cn1_data = cn1_path / 'data'
    cn2_data = cn2_path / 'data'
    cn1_dev_list = cn1_path / 'dev' / 'dev.lst'
    cn1_dev_spk = [line.strip() for line in open(cn1_dev_list)]
    cn2_dev_spk = [folder.name for folder in cn2_data.iterdir()]
    cn1_test_spk = set([folder.name for folder in cn1_data.iterdir()]).difference(set(cn1_dev_spk))

    def get_data(folder, spk_list: List, dataset: str):
        data = {}
        for wav in folder.rglob('*.wav'):
            name = str(wav)
            prefix, spk, file = name.rsplit('/', maxsplit=3)
            if spk in spk_list:
                if spk not in data:
                    data[spk] = []
                data[spk].append((spk, f'{spk}/{file}', dataset, wav))
        return data
    
    cn1_dev_data = get_data(cn1_data, cn1_dev_spk, 'cnceleb1_dev')
    cn1_test_data = get_data(cn1_data, cn1_test_spk, 'cnceleb1_test')
    cn2_dev_data = get_data(cn2_data, cn2_dev_spk, 'cnceleb2_dev')

    return cn1_dev_data, cn1_test_data, cn2_dev_data

def create_shard(
    data: Dict[str, List[Tuple[str, str, str, Path]]], 
    shard_path: Path,
    shard_name_pattern: str,
    samples_per_shard: int = 5000,
    sequential_same_speaker_samples: int = 4,
    min_speakers_per_shard: int = 500,
    ensure_all_data_in_shard: bool = True,
    discard_partial_shards: bool = False,
    compress: bool = True
):
    # data: {spk_id: [(spk, utt, dataset, Path), (), ...]}
    # egs: {id00001: [(id00001, id00001/abc/00001, voxceleb, Path(/.../.../id00001/abc/00001.wav)), (...), ...]}
    shard_path.mkdir(parents=True, exist_ok=True)
    
    for speaker_id in data.keys():
        random.shuffle(data[speaker_id])

    all_speaker_ids = list(data.keys()) # [id00001, id00002, ...]
    all_sample_ids = [] # [id00001/abc/00001, id00001/abc/00002, ...]
    for spk, samples in data.items():
        for sample in samples:
            all_sample_ids.append(sample[1])
    spk2idx = {
        speaker_id: idx for idx, speaker_id in enumerate(sorted(all_speaker_ids))
    } # {id00001: 0, id00002: 1, ...}

    meta_dict = {
        "speaker_ids": all_speaker_ids,
        "sample_ids": all_sample_ids,
        "speaker_id_to_idx": spk2idx,
        "num_samples": len(all_sample_ids),
        "num_speakers": len(all_speaker_ids),
    }

    with (shard_path / "meta.json").open("w") as f:
        json.dump(meta_dict, f)

    shards_list = []
    
    def samples_left():
        num_samples_left = sum(len(v) for v in data.values())
        num_valid_speakers = sum(
            len(v) >= sequential_same_speaker_samples for v in data.values()
        )

        # a shard should contain at least 2 different speakers
        if num_valid_speakers >= 2 or ensure_all_data_in_shard:
            return num_samples_left
        else:
            return 0

    def valid_speakers(n: int, previous_id: Optional[str] = None):
        return [k for k in data.keys() if len(data[k]) >= n and k != previous_id]

    def pop_n_samples(
        n: int, current_speakers_in_shard: Set[str], previous_id: Optional[str] = None
    ):
        valid_speaker_ids = valid_speakers(n, previous_id)

        if len(current_speakers_in_shard) < min_speakers_per_shard:
            valid_speaker_ids = [
                sid for sid in valid_speaker_ids if sid not in current_speakers_in_shard
            ]

        if len(valid_speaker_ids) == 0:
            raise ValueError(
                f"shard cannot be guaranteed to have {min_speakers_per_shard=}"
            )

        samples_per_speaker = [len(data[k]) for k in valid_speaker_ids]
        random_speaker_id = random.choices(valid_speaker_ids, samples_per_speaker)[0]
        current_speakers_in_shard.add(random_speaker_id)
        popped_samples = []

        for _ in range(n):
            sample_list = data[random_speaker_id]
            popped_samples.append(
                sample_list.pop(random.randint(0, len(sample_list) - 1))
            )

        return popped_samples, random_speaker_id, current_speakers_in_shard

    
    # write shards
    while samples_left() > 0:
        shard = []
        speakers_in_shard = set()
        previous = None

        print(
            f"determined shards={len(shards_list):>4}\t"
            f"samples left={samples_left():>9,d}\t"
            f"speakers left="
            f"{len(valid_speakers(sequential_same_speaker_samples, previous)):>4,d}"
        )
        while len(shard) < samples_per_shard and samples_left() > 0:
            samples, previous, speakers_in_shard = pop_n_samples(
                n=sequential_same_speaker_samples,
                current_speakers_in_shard=speakers_in_shard,
                previous_id=previous,
            )
            for spk, utt, dataset, f in samples:
                shard.append((spk, spk2idx[spk], utt, dataset, f))

        shards_list.append(shard)

    # assert all data is in a shard
    if ensure_all_data_in_shard:
        assert sum(len(v) for v in data.values()) == 0

    # remove any shard which does share the majority amount of samples
    if discard_partial_shards:
        unique_len_count = defaultdict(int)
        for lst in shards_list:
            unique_len_count[len(lst)] += 1

        if len(unique_len_count) > 2:
            raise ValueError("expected at most 2 unique lengths")

        if len(unique_len_count) == 0:
            raise ValueError("expected at least 1 unique length")

        majority_len = -1
        majority_count = -1
        for unique_len, count in unique_len_count.items():
            if count > majority_count:
                majority_len = unique_len
                majority_count = count

        shards_list = [lst for lst in shards_list if len(lst) == majority_len]
    
        # seems like disk write speed only allows for 1 process anyway :/
    with multiprocessing.Pool(processes=1) as p:
        for idx, shard_content in enumerate(shards_list):
            args = {
                "shard_name": shard_name_pattern.format(idx=idx),
                "shards_path": shard_path,
                "data_tpl": shard_content,
                "compress": compress,
            }
            p.apply_async(
                write_shard,
                kwds=args,
                error_callback=lambda x: print(
                    f"error in apply_async ``write_shard!\n{x}"
                ),
            )

        p.close()
        p.join()


def write_shard(
    shard_name: str, 
    shards_path: Path, 
    data_tpl: List, 
    compress: bool = True
):
    if shard_name.endswith(".tar.gz"):
        # `pigz` will automatically add extension (and would break if it's
        # already there)
        shard_name = shard_name.split(".tar.gz")[0]

    if not shard_name.endswith(".tar"):
        shard_name += ".tar"

    shard_path = str(shards_path / shard_name)
    print(f"writing shard {shard_path}")
    # note that we manually compress with `pigz` which is a lot faster than python
    with wds.TarWriter(shard_path) as sink:
        for spk, spk_id, utt, dataset, f in data_tpl:
            # load the audio tensor
            tensor, sample_rate = torchaudio.load(str(f))

            if torch.any(torch.isnan(tensor)):
                raise ValueError(f"NaN value in wav file of {spk=} at {f=}")

            # create sample to write
            sample = {
                "__key__": utt,
                "wav.pyd": tensor,
                "meta.json": {
                    'dataset': dataset, 
                    "speaker": spk,
                    "utterance": utt,
                    "speaker_id": spk_id,
                    "num_frames": len(tensor.squeeze()),
                    "sampling_rate": sample_rate,
                },
            }

            # write sample to sink
            sink.write(sample)
            # delete audio file on disk
            # f.unlink()

    if compress:
        subprocess.call(
            ["pigz", shard_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
