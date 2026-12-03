import json
import os
from math import log
from statistics import median


def q75(vals):
    s = sorted(vals)
    return s[min(len(s) - 1, (3 * len(s)) // 4)]


def q25(vals):
    s = sorted(vals)
    return s[len(s) // 4]


def rollstat(y, w, stat):
    h = w // 2
    return [stat(y[max(0, i - h):i + h + 1]) for i in range(len(y))]


def classify(t, v):
    n = len(t)
    if n == 0:
        return 'insufficient_data', None
    med = median(v)
    top = [x for x in v if x > med]
    scale = median(top) if top else med
    # a floor-dominated series sinks every percentile anchor into the floor
    # cluster; if a large multiplicative gap separates a big low cluster
    # from the rest, anchor the scale above the gap instead
    sv = sorted(v)
    best_gap = log(3.0)
    cut = None
    for i in range(n - 1):
        if i + 1 >= 0.2 * n and sv[i] > 0 and sv[i + 1] / sv[i] > best_gap:
            best_gap = sv[i + 1] / sv[i]
            cut = i
    if cut is not None:
        scale = median(sv[cut + 1:])
    low_thr = scale / 6.0

    # --- separate floor (inactive) readings from active ones ---
    is_low = [x < low_thr for x in v]
    floor = [False] * n
    for i in range(n):
        if not is_low[i]:
            continue
        prev_ok = i > 0 and not is_low[i - 1] and t[i] - t[i - 1] <= 2.0
        next_ok = i < n - 1 and not is_low[i + 1] and t[i + 1] - t[i] <= 2.0
        if not (prev_ok and next_ok):
            floor[i] = True
    for i in range(n):
        if floor[i] or is_low[i]:
            continue
        pl = i - 1
        while pl >= 0 and floor[pl]:
            pl -= 1
        nr = i + 1
        while nr < n and floor[nr]:
            nr += 1
        far_l = pl < 0 or t[i] - t[pl] > 2.0
        far_r = nr >= n or t[nr] - t[i] > 2.0
        near_floor = (i > 0 and floor[i - 1]) or (i < n - 1 and floor[i + 1])
        if near_floor and far_l and far_r:
            floor[i] = True

    act = [i for i in range(n) if not floor[i]]
    ta = [t[i] for i in act]
    va = [v[i] for i in act]
    m = len(act)

    # --- insufficient_data rules A and B (precedence over shape) ---
    if m < 15:
        return 'insufficient_data', None
    if ta[-1] - ta[0] < 14.0:
        return 'insufficient_data', None

    # --- baseline statistic: a series with a large low operating mode is
    # tracked by its upper quartile, otherwise by the median ---
    y = [log(x) for x in va]
    upper = q75(y)
    low_flags = [x < upper - log(2.2) for x in y]
    high_flags = [x >= upper - log(1.3) for x in y]
    both = 0
    wins = 0
    for i in range(m):
        lo_i = max(0, i - 7)
        hi_i = min(m, i + 8)
        if hi_i - lo_i >= 8:
            wins += 1
            if any(low_flags[lo_i:hi_i]) and any(high_flags[lo_i:hi_i]):
                both += 1
    bimodal = (both / wins) >= 0.5 if wins else False
    stat = median
    win = 9

    # --- glitch cleaning for baseline estimation (timestamps stay);
    # a reading with a same-level neighbour nearby belongs to a mode ---
    clean = [True] * m
    for _ in range(2):
        for i in range(m):
            if not clean[i]:
                continue
            nb = [j for j in range(max(0, i - 4), min(m, i + 5))
                  if j != i and clean[j]]
            if any(abs(y[j] - y[i]) < 0.35 for j in nb):
                continue
            left = [y[j] for j in nb if j < i]
            right = [y[j] for j in nb if j > i]
            if len(left) >= 2 and len(right) >= 2:
                if abs(y[i] - median(left)) > 1.4 and abs(y[i] - median(right)) > 1.4:
                    clean[i] = False
    pts = [(ta[i], y[i]) for i in range(m) if clean[i]]
    if len(pts) > 3000:
        # bin dense series down so every later pass stays fast; the time
        # cap is 1.2 s per case however many readings the case holds
        nb = 2000
        t0, t1 = pts[0][0], pts[-1][0]
        width_b = (t1 - t0) / nb or 1.0
        bins = {}
        for tx, yx in pts:
            b = min(nb - 1, int((tx - t0) / width_b))
            bins.setdefault(b, []).append((tx, yx))
        pts = [(median([p[0] for p in g]), median([p[1] for p in g]))
               for _, g in sorted(bins.items())]
    pt = [p[0] for p in pts]
    py = [p[1] for p in pts]
    k = len(pts)
    if k < 8:
        return 'no_change', None
    if bimodal:
        # track the upper operating mode alone: a shift in the mix of the
        # two modes is not a change, a shift of the upper level is
        thr = (q25(py) + q75(py)) / 2.0
        upts = [(pt[i], py[i]) for i in range(k) if py[i] >= thr]
        if len(upts) >= 12:
            pt = [p[0] for p in upts]
            py = [p[1] for p in upts]
            k = len(upts)
    r = rollstat(py, win, stat)

    # --- locate the dominant upward departure (windowed contrast);
    # the window scales with the series so gradual events register ---
    W = max(12, k // 6)
    s_star = None
    d_win = 0.0
    if k >= 2 * W:
        for s in range(W, k - W + 1):
            d = stat(py[s:s + W]) - stat(py[s - W:s])
            if d > d_win:
                d_win = d
                s_star = s
    else:
        for s in range(4, k - 3):
            d = median(py[s:]) - median(py[:s])
            if d > d_win:
                d_win = d
                s_star = s
    if s_star is None or d_win < log(1.18):
        return tail_check(ta, pt, py)
    pre_med = median(r[:s_star])
    post_med = median(r[s_star:])
    if post_med - pre_med < log(1.12) and max(r[s_star:]) - pre_med < log(1.35):
        return tail_check(ta, pt, py)
    peak_post = max(r[s_star:])
    d_full = peak_post - pre_med

    # --- onset: abrupt transitions are located by a local contrast peak;
    # gradual ones by walking the smoothed baseline back to the pre level ---
    pre_loc = median(r[max(0, s_star - 12):s_star])
    d_loc = peak_post - pre_loc
    l50 = pre_loc + 0.50 * d_loc
    l75 = pre_loc + 0.75 * d_loc
    i25 = s_star
    while i25 > 0 and r[i25 - 1] >= l50:
        i25 -= 1
    i75 = None
    for i in range(i25, k):
        if r[i] >= l75:
            i75 = i
            break
    width = (pt[i75] - pt[i25]) if i75 is not None else 1e9
    if width <= 3.0:
        lo_s = max(5, i25 - 10)
        while lo_s < i25 and pt[i25] - pt[lo_s] > 6.0 and pt[lo_s + 1] - pt[lo_s] > 6.0:
            lo_s += 1
        hi_s = min(k - 5, (i75 if i75 is not None else s_star) + 6)
        bs, bd = None, -1e9
        for s in range(lo_s, hi_s + 1):
            d = stat(py[s:s + 5]) - stat(py[s - 5:s])
            if d > bd:
                bd = d
                bs = s
        oi = bs if bs is not None else s_star
    else:
        # gradual: walk the smoothed baseline back from the split to where
        # it was last at the pre level; never walk across a long gap
        band = pre_med + 0.08 * d_full
        oi = s_star
        while (oi > 0 and r[oi - 1] > band and pt[s_star] - pt[oi - 1] <= 45.0
               and pt[oi] - pt[oi - 1] <= 6.0):
            oi -= 1
    onset = pt[0] if oi == 0 else (pt[oi - 1] + pt[oi]) / 2.0

    # confirmation gate on the full active series (mode filtering, when it
    # applied, must not shrink the post-onset group the rules count)
    full_t = [p[0] for p in pts]
    post_full = [x for x in full_t if x >= onset]
    if len(post_full) < 7 or (post_full and post_full[-1] - post_full[0] < 14.0):
        return tail_check(ta, pt, py)

    post_r = r[oi:]
    tail_n = max(3, k // 8)
    end_med = median(r[-tail_n:])
    if peak_post - end_med > 0.30 * d_full and end_med - pre_med < 0.60 * d_full:
        if is_transient(t, pt, oi, r, pre_med, d_full):
            return 'no_change', None
        return 'spike_recovery', onset
    # still climbing through the final stretch?
    q8 = max(2, len(post_r) // 8)
    end_slope = median(post_r[-q8:]) - median(post_r[-2 * q8:-q8])
    if end_slope > log(1.07):
        return 'sustained_rise', onset
    flat = sum(1 for x in post_r if abs(x - end_med) < log(1.09))
    if flat / len(post_r) > 0.5:
        return 'step_stable', onset
    q = max(2, len(post_r) // 4)
    late = median(post_r[-q:])
    mid = median(post_r[-2 * q:-q]) if len(post_r) >= 2 * q else median(post_r[:q])
    if late - mid > log(1.10):
        return 'sustained_rise', onset
    return 'step_stable', onset


def is_transient(t, pt, oi, r, pre_med, d_full):
    onset_t = pt[oi]
    prev_t = None
    for x in t:
        if x >= onset_t:
            break
        prev_t = x
    if prev_t is None or onset_t - prev_t < 5.0:
        return False
    # a restart transient has collapsed again within about a week
    later = [r[i] for i in range(oi, len(pt)) if onset_t + 5.0 <= pt[i] <= onset_t + 12.0]
    if not later:
        later = [r[i] for i in range(oi, len(pt)) if pt[i] > onset_t + 5.0][:1]
    return bool(later) and median(later) < pre_med + 0.3 * d_full


def tail_check(ta, pt, py):
    # rule C: a clear upward departure only at the very end
    k = len(py)
    if k < 8:
        return 'no_change', None
    base = median(py[:max(4, k - 6)])
    s = k
    while s > 0 and py[s - 1] > base + log(1.3):
        s -= 1
    n_elev = k - s
    if n_elev == 0 or s == 0:
        return 'no_change', None
    if 2 <= n_elev <= 5:
        mid = (pt[s - 1] + pt[s]) / 2.0
        if ta[-1] - mid < 7.0:
            return 'insufficient_data', None
    return 'no_change', None


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name), 'r', encoding='utf-8') as f:
            data = json.loads(f.readline())
        label, onset = classify(data['timestamps'], data['values'])
        out = {'label': label, 'onset_time': onset}
        with open(os.path.join(out_dir, name[:-3] + '.out'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(out) + '\n')


if __name__ == '__main__':
    main()
