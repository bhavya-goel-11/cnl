"""Learn solution templates from purchase data instead of only hand-writing them.

A 'basket' is the set of products an account starts buying in a 4-month window
(products it had not bought in the 6 months before). Bundles that keep appearing
together across accounts, spanning 2+ divisions, are candidate solution templates."""
from itertools import combinations
import numpy as np
from catalog import CATEGORIES


def baskets(lines, T, win=4, step=2, gap=6):
    out = []
    by_acc = lines[lines.month < T].groupby("account_id")
    for _, g in by_acc:
        cm = g.groupby("category").month.apply(lambda s: np.sort(s.unique()))
        for start in range(0, T - win + 1, step):
            b = []
            for c, ms in cm.items():
                inwin = ms[(ms >= start) & (ms < start + win)]
                if len(inwin) and not ((ms >= start - gap) & (ms < start)).any():
                    b.append(c)
            if len(b) >= 3 and len({CATEGORIES[c][0] for c in b}) >= 2:
                out.append(frozenset(b))
    return out


def mine(lines, T, min_count=None, max_size=6, min_lift=4.0, top=20):
    B = baskets(lines, T)
    n = len(B)
    if not n:
        return []
    min_count = min_count or max(8, int(0.003 * n))
    item_cnt = {}
    for b in B:
        for c in b:
            item_cnt[c] = item_cnt.get(c, 0) + 1
    p1 = {c: k / n for c, k in item_cnt.items()}
    freq = {}
    level = {}
    for b in B:                                   # size-3 itemsets
        for t in combinations(sorted(b), 3):
            level[t] = level.get(t, 0) + 1
    level = {k: v for k, v in level.items() if v >= min_count}
    freq.update(level)
    k = 3
    while level and k < max_size:                 # grow by one item at a time (apriori)
        cand = {}
        keys = list(level)
        for t in keys:
            for c in item_cnt:
                if c > t[-1]:
                    cand[t + (c,)] = 0
        for b in B:
            if len(b) <= k:
                continue
            for t in cand:
                if t[-1] in b and all(x in b for x in t):
                    cand[t] += 1
        level = {t: v for t, v in cand.items() if v >= min_count}
        freq.update(level)
        k += 1
    # keep itemsets far more common than chance, spanning 2+ divisions; prefer maximal ones
    scored = []
    for t, v in freq.items():
        exp = n * np.prod([p1[c] for c in t])
        lift = v / max(exp, 1e-9)
        if lift >= min_lift and len({CATEGORIES[c][0] for c in t}) >= 2:
            scored.append((len(t), v, lift, t))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    chosen = []
    for size, v, lift, t in scored:
        s = set(t)
        if any(len(s & set(c)) / len(s | set(c)) >= 0.5 for c in chosen):
            continue
        chosen.append(t)
        if len(chosen) >= top:
            break
    return [list(t) for t in chosen]


def name_bundle(comps):
    labs = [CATEGORIES[c][1] for c in comps[:3]]
    return "Learned bundle: " + ", ".join(labs) + (f" +{len(comps) - 3}" if len(comps) > 3 else "")


def recovery(mined, true_templates):
    """Best Jaccard match of each true template among mined ones."""
    res = {}
    for k, comps in true_templates.items():
        s = set(comps)
        res[k] = round(max((len(s & set(m)) / len(s | set(m)) for m in mined), default=0), 2)
    return res
