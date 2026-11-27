"""Stage frozen line-query observations without changing their values or order."""

from collections import Counter

import numpy as np
import torch

from scripts import direct_line_query_control as control


def bitwise_equal(left, right):
    """Compare payloads including NaN sentinels in unknown-peak labels."""
    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def split_batch(planned, labels):
    primary, extra = zip(*planned)
    attached = [i for i, index in enumerate(extra) if index >= 0]
    indices = list(primary) + [extra[i] for i in attached]
    return attached, indices, [labels[i] for i in indices]


class FrozenInputReader:
    def __init__(self, arrays, labels, order, cache_gib=0):
        self.arrays = arrays
        self.labels = labels
        self.place = {}
        self.resident = []
        row_bytes = sum(x[0].nbytes for x in arrays)
        count = int(cache_gib * 2**30) // row_bytes
        if count:
            frequency = Counter(i for scheduled in order for i in scheduled if i >= 0)
            important = [i for i, times in frequency.most_common(count) if times > 1]
            self.place = {idx: j for j, idx in enumerate(important)}
            for array in arrays:
                bank = torch.empty((len(important), *array.shape[1:]),
                                   dtype=torch.from_numpy(np.empty(0, dtype=array.dtype)).dtype, device="cuda")
                for j in range(0, len(important), 32):
                    pick = important[j:j + 32]
                    bank[j:j + len(pick)].copy_(torch.from_numpy(array[pick]))
                self.resident.append(bank)
        self.cache_bytes = len(self.place) * row_bytes

    def synchronous(self, planned):
        attached, indices, items = split_batch(planned, self.labels)
        return (attached, indices, items, control.gpu_batch(items, include_mixture=False),
                [torch.from_numpy(x[indices]).cuda() for x in self.arrays], 0)

    def queued(self, plans, buffered, workers):
        copy = torch.cuda.Stream()
        compute = torch.cuda.current_stream()

        def collate(planned):
            attached, indices, items = split_batch(planned, self.labels)
            hot = [p for p, i in enumerate(indices) if i in self.place]
            cold = [p for p, i in enumerate(indices) if i not in self.place]
            addresses = [self.place[indices[p]] for p in hot]
            ids = [indices[p] for p in cold]
            pin = lambda a: torch.from_numpy(a).pin_memory()
            if ids:
                payload = [pin(x[ids]) for x in self.arrays]
            else:
                payload = [None] * len(self.arrays)
            batch = control.gpu_batch(items, include_mixture=False, device="cpu")
            batch = {k: v.pin_memory() for k, v in batch.items()}
            spots = [pin(np.asarray(x, dtype=np.int64)) if x else None for x in (hot, cold, addresses)]
            return attached, indices, items, batch, payload, spots, len(hot)

        def transfer(host):
            attached, indices, items, batch, payload, spots, hot_count = host
            features = []
            with torch.cuda.stream(copy):
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                if not hot_count:
                    features = [x.cuda(non_blocking=True) for x in payload]
                else:
                    use, miss, pick = [x.cuda(non_blocking=True) if x is not None else None for x in spots]
                    for bank, upload in zip(self.resident, payload):
                        hits = bank.index_select(0, pick)
                        if miss is None:
                            feature = hits
                        else:
                            feature = hits.new_empty((len(indices), *hits.shape[1:]))
                            feature.index_copy_(0, use, hits)
                            feature.index_copy_(0, miss, upload.cuda(non_blocking=True))
                        features.append(feature)
                ready = copy.record_event()
            return attached, indices, items, batch, features, hot_count, ready

        hosts = iter(buffered(collate, plans, workers=workers, capacity=workers + 2))
        host = next(hosts, None)
        pending = transfer(host) if host is not None else None
        while pending is not None:
            attached, indices, items, batch, features, hits, ready = pending
            host = next(hosts, None)
            pending = transfer(host) if host is not None else None
            compute.wait_event(ready)
            for tensor in (*batch.values(), *features):
                tensor.record_stream(compute)
            yield attached, indices, items, batch, features, hits
