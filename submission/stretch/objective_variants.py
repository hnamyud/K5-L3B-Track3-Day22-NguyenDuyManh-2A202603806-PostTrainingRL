"""Bonus S4: Objective variants (Dr. GRPO and sequence-level importance sampling)."""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Dr. GRPO unbiased group advantages: subtract group mean without dividing by std."""
    if not isinstance(rewards, list) or not _is_int(G) or G < 1 or len(rewards) % G != 0:
        raise ValueError("rewards must be a list with length divisible by positive int G")
    vals = []
    for r in rewards:
        if not _is_finite(r):
            raise ValueError("Each reward must be a finite number")
        vals.append(float(r))
    out: list[float] = []
    for start in range(0, len(vals), G):
        group = vals[start : start + G]
        mean_g = sum(group) / G
        out.extend(float(r - mean_g) for r in group)
    return out


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Dr. GRPO constant-normalized loss: sum(masked token losses) / (B * max_len)."""
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len must be a positive int")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if not per_token:
        return 0.0

    total = 0.0
    for pt_row, m_row in zip(per_token, mask):
        if not isinstance(pt_row, list) or not isinstance(m_row, list) or len(pt_row) != len(m_row):
            raise ValueError("Each row of per_token and mask must have equal length")
        for x, m in zip(pt_row, m_row):
            if not _is_finite(x):
                raise ValueError("Token loss must be finite")
            if not _is_int(m) or m not in (0, 1):
                raise ValueError("Mask values must be 0 or 1")
            if m == 1:
                total += float(x)

    return float(total / (len(per_token) * max_len))


def sequence_is_loss(log_ratios: list[float], adv: float, eps_low: float = 0.2,
                     eps_high: float | None = None) -> float:
    """Length-normalized sequence-level importance sampling surrogate loss (GSPO-style).

    Uses geometric mean ratio s = exp(mean(log_ratios)) to keep scale stable across lengths.
    """
    if not isinstance(log_ratios, list) or not log_ratios:
        raise ValueError("log_ratios must be a non-empty list")
    if not _is_finite(adv) or not _is_finite(eps_low) or eps_low < 0:
        raise ValueError("adv must be finite and eps_low must be finite non-negative")
    eh = float(eps_low) if eps_high is None else float(eps_high)
    if eps_high is not None and (not _is_finite(eps_high) or eps_high < 0):
        raise ValueError("eps_high must be finite non-negative or None")

    vals = []
    for lr in log_ratios:
        if not _is_finite(lr):
            raise ValueError("Each log_ratio must be finite")
        vals.append(float(lr))

    seq_ratio = math.exp(sum(vals) / len(vals))
    clipped = min(max(seq_ratio, 1.0 - float(eps_low)), 1.0 + eh)
    a = float(adv)
    return float(-min(seq_ratio * a, clipped * a))
