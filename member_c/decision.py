"""Decision rule shared by the evaluation (member_c) and the demo (member_d).

Both import this file, so the demo cannot drift from the numbers in runs/final/.
"""

DECISIONS = ("correct", "needs_practice", "uncertain")


def decide(p_mis: float, threshold: float, band: float) -> tuple[int, int, str]:
    """Return (pred, abstain, decision) for one probability of mispronunciation.

    pred      1 = mispronounced, 0 = correct (the side of the threshold, kept even when abstaining)
    abstain   1 when p_mis is closer than `band` to the threshold
    decision  "uncertain", "needs_practice" or "correct"
    """
    p = float(p_mis)
    pred = int(p >= threshold)
    if abs(p - threshold) < band:
        return pred, 1, "uncertain"
    return pred, 0, "needs_practice" if pred else "correct"
