# Tests for edit_align and ctc_align (notebook section 10). No dataset or GPU needed.
# Run:  python member_b/test_alignment.py
import itertools

import numpy as np

from alignment import edit_align, ctc_align

# edit_align
mp_, ops_, d_ = edit_align(['H', 'a', 'S'], ['H', 'a', 's'])
assert d_ == 1 and mp_ == {0: 0, 1: 1, 2: 2} and [o[0] for o in ops_] == ['match', 'match', 'sub']

mp_, ops_, d_ = edit_align(['a', 'b', 'c'], ['a', 'c'])
assert d_ == 1 and mp_[1] is None and mp_[2] == 1

mp_, ops_, d_ = edit_align(['a'], ['a', 'b'])
assert d_ == 1 and ops_[-1][0] == 'ins'

# ctc_align against brute force: all frame label sequences that collapse to the target
rg = np.random.default_rng(0)
T_, V_ = 7, 3

for target in [[1], [1, 2], [1, 1], [2, 1, 2]]:
    for _ in range(5):
        lp_ = np.log(rg.dirichlet(np.ones(V_), size=T_))

        # best score over every frame sequence that collapses to the target
        best = None
        for seq in itertools.product(range(V_), repeat=T_):
            out, last = [], -1
            for x in seq:
                if x != last and x != 0:
                    out.append(x)
                last = x
            if out == target:
                sc = sum(lp_[t, s] for t, s in enumerate(seq))
                if best is None or sc > best:
                    best = sc

        path_, score_ = ctc_align(lp_, target, blank=0)
        ext_ = [0]
        for x in target:
            ext_ += [x, 0]
        assert best is not None and abs(score_ - best) < 1e-9, (target, score_, best)

        # the returned path must collapse to the target
        out, last = [], -1
        for x in [ext_[s] for s in path_]:
            if x != last and x != 0:
                out.append(x)
            last = x
        assert out == target

assert ctc_align(np.zeros((2, 3)), [1, 2, 1], 0) == (None, None)   # target longer than the audio
print('edit_align and ctc_align tests passed')
