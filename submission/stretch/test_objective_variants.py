"""Hand-calculated unit tests for Bonus S4 objective variants."""

import math
import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_is_loss,
)


def test_dr_grpo_advantages_hand_example():
    # Group [1, 0, 0, 1] -> mean = 0.5 -> unscaled advantages = [+0.5, -0.5, -0.5, +0.5]
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    # Group [1, 1, 1, 0] -> mean = 0.75 -> [+0.25, +0.25, +0.25, -0.75]
    assert dr_grpo_advantages([1.0, 1.0, 1.0, 0.0], G=4) == pytest.approx([0.25, 0.25, 0.25, -0.75])


def test_dr_grpo_loss_vs_grpo_and_dapo_hand_example():
    # per_token = [[-1], [1, 1, 1]], all mask=1, max_len=4, B=2
    # GRPO: mean([-1.0, 1.0]) = 0.0
    # DAPO: (-1 + 1 + 1 + 1) / 4 = 0.5
    # Dr. GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)


def test_sequence_is_loss_hand_example():
    # Geometric mean of [1.5, 1.5] is 1.5.
    # With adv=+1, symmetric clip [0.8, 1.2] -> clipped=1.2 -> loss = -1.2
    lr_hi = [math.log(1.5), math.log(1.5)]
    assert sequence_is_loss(lr_hi, adv=1.0, eps_low=0.2) == pytest.approx(-1.2)
    # With Clip-Higher [0.8, 1.28] -> clipped=1.28 -> loss = -1.28
    assert sequence_is_loss(lr_hi, adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.28)
    # Geometric mean of [0.5, 0.5] is 0.5.
    # With adv=-1, clip [0.8, 1.2] -> min(0.5*(-1), 0.8*(-1)) = -0.8 -> loss = +0.8
    lr_lo = [math.log(0.5), math.log(0.5)]
    assert sequence_is_loss(lr_lo, adv=-1.0, eps_low=0.2) == pytest.approx(0.8)
