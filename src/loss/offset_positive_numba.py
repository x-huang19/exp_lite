"""Optional compiled implementation of positive offset target construction."""
import numpy as np
from numba import njit


@njit(cache=False)
def fill(freq, active, unknown, boundary, valid, origin, lags, offsets, st, sf, labels, mask, counts):
    ntracks, frames = freq.shape
    tc, fc = mask.shape[1:]
    for owner in range(ntracks):
        for qt in range(tc):
            q = qt * st
            qf = int(np.floor((freq[owner, q] - origin) / sf + .5))
            if qf < 0 or qf >= fc:
                continue
            for li in range(len(lags)):
                source = qt + lags[li]
                if source < 0 or source >= tc:
                    continue
                counts[0] += 1
                s = source * st
                is_active = True
                uncertain = False
                for dt in range(st):
                    if not active[owner, q+dt] or not active[owner, s+dt]:
                        is_active = False
                    if unknown[owner, q+dt] or unknown[owner, s+dt] or boundary[owner, q+dt] or boundary[owner, s+dt]:
                        uncertain = True
                if not is_active:
                    counts[2] += 1
                    continue
                if uncertain:
                    counts[3] += 1
                    continue
                source_f = int(np.floor((freq[owner, s] - origin) / sf))
                valid_pixels = 0 <= source_f < fc
                if valid_pixels:
                    for dt in range(st):
                        for df in range(sf):
                            if not valid[q+dt, qf*sf+df] or not valid[s+dt, source_f*sf+df]:
                                valid_pixels = False
                if not valid_pixels:
                    counts[4] += 1
                    continue
                anchor = origin + qf * sf
                delta = (freq[owner, s] - anchor) / sf
                if delta < offsets[0] or delta > offsets[-1]:
                    counts[7] += 1
                    continue
                weights = np.zeros(len(offsets), dtype=np.float64)
                support = np.zeros(len(offsets), dtype=np.bool_)
                total = 0.
                for oi in range(len(offsets)):
                    offset = offsets[oi]
                    if qf+offset < 0 or qf+offset >= fc:
                        continue
                    weights[oi] = max(0., 1. - abs(offset-delta))
                    total += weights[oi]
                    for dt in range(st):
                        if abs(offset-(freq[owner, s+dt]-anchor)/sf) < 1.:
                            support[oi] = True
                if total <= 0.:
                    counts[7] += 1
                    continue
                query_conflict = False
                source_conflict = False
                for other in range(ntracks):
                    if other == owner:
                        continue
                    for dt in range(st):
                        t = q+dt
                        if (active[other,t] or unknown[other,t] or boundary[other,t]) and int(np.floor((freq[other,t]-origin)/sf+.5)) == qf:
                            query_conflict = True
                            break
                    if query_conflict:
                        break
                    for dt in range(st):
                        t = s+dt
                        if active[other,t] or unknown[other,t] or boundary[other,t]:
                            for oi in range(len(offsets)):
                                if support[oi] and abs(offsets[oi]-(freq[other,t]-anchor)/sf) < 1.:
                                    source_conflict = True
                                    break
                        if source_conflict:
                            break
                    if source_conflict:
                        break
                if query_conflict:
                    counts[5] += 1
                    continue
                if source_conflict:
                    counts[6] += 1
                    continue
                if mask[li, qt, qf]:
                    mask[li, qt, qf] = False
                    for oi in range(len(offsets)):
                        labels[li, oi, qt, qf] = 0.
                    counts[5] += 1
                    continue
                for oi in range(len(offsets)):
                    labels[li, oi, qt, qf] = weights[oi] / total
                mask[li, qt, qf] = True
