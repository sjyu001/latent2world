"""Confidence gate (paper Algorithm 2): is the judge consulted at this step? Threshold 0.95 online, 1.0 offline."""

TERMINAL_TYPES = ("answer", "status", "terminate")


def gate_open(actions, confidences, k=3, threshold=0.95):
    """-> (open, reason). Candidates are best-first. Closed when:
      lt_k      fewer than K candidates
      terminal  the top candidate ends the episode
      one_hi    exactly one candidate reaches the threshold
      dup12     the top two candidates are identical
    """
    if len(actions) < k:
        return False, "lt_k"
    if actions[0].get("action_type") in TERMINAL_TYPES:
        return False, "terminal"
    if sum(1 for c in confidences if c >= threshold) == 1:
        return False, "one_hi"
    if actions[0] == actions[1]:
        return False, "dup12"
    return True, "open"
