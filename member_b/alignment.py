# The two alignment functions (notebook section 10), shared by steps 03 and the tests.
# edit_align aligns phone sequences; ctc_align is Viterbi forced alignment on frame log-probs.
import numpy as np


def edit_align(ref, hyp):
    # Levenshtein alignment. Ties: match/sub first, then deletion, then insertion.
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (ref[i-1] != hyp[j-1]))

    mp, ops = {}, []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i-1, j-1] + (ref[i-1] != hyp[j-1]):
            ops.append(('match' if ref[i-1] == hyp[j-1] else 'sub', i-1, j-1))
            mp[i-1] = j-1
            i, j = i-1, j-1
        elif i > 0 and d[i, j] == d[i-1, j] + 1:
            ops.append(('del', i-1, None))
            mp[i-1] = None
            i -= 1
        else:
            ops.append(('ins', i, j-1))   # inserted between ref[i-1] and ref[i]
            j -= 1

    return mp, ops[::-1], int(d[n, m])


def ctc_align(logp, ids, blank=0):
    # Viterbi forced alignment. Returns (state_path, score). Phone j owns the frames where path == 2*j+1.
    logp = np.asarray(logp, dtype=np.float64)
    T, L = len(logp), len(ids)
    if L == 0 or T < L:
        return None, None

    ext = np.full(2 * L + 1, blank)
    ext[1::2] = ids
    S = len(ext)

    skip = np.zeros(S, dtype=bool)                 # s-2 -> s allowed for a label different from the previous label
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    dp = np.full((T, S), -np.inf)
    back = np.zeros((T, S), dtype=int)
    dp[0, 0] = logp[0, ext[0]]
    dp[0, 1] = logp[0, ext[1]]

    for t in range(1, T):
        prev = dp[t - 1]
        cand = np.stack([
            prev,                                              # stay
            np.r_[-np.inf, prev[:-1]],                         # from s-1
            np.where(skip, np.r_[-np.inf, -np.inf, prev[:-2]], -np.inf)   # from s-2
        ])
        k = cand.argmax(0)
        dp[t] = cand[k, np.arange(S)] + logp[t, ext]
        back[t] = np.arange(S) - k

    end = S - 1 if dp[-1, S - 1] >= dp[-1, S - 2] else S - 2
    if not np.isfinite(dp[-1, end]):
        return None, None

    path = np.zeros(T, dtype=int)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = back[t, s]

    return path, float(dp[-1, end])
