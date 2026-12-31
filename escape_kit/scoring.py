"""The practice score: the same formula a live event uses.

::

    speed = 100 × (1 − elapsed / time limit)           floored at 0
    cost  = 100 × (1 − min(cost, budget) / budget)
    score = quality × (0.70 + 0.20 × speed/100 + 0.10 × cost/100)

``quality`` is 100 for a correct answer and 0 otherwise, so being right is worth
70 points, and the last 30 go to how fast (20) and how cheaply (10) you got
there. A local score is for comparing your own runs. It is never a competition
result, and every place that shows it says ``scoring_mode: local``.
"""

from dataclasses import asdict, dataclass
from typing import Any

W_BASE, W_SPEED, W_COST = 0.70, 0.20, 0.10
SCORING_MODE = "local"


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def speed_axis(elapsed_ms: float, time_limit_s: float) -> float:
    """``100 × (1 − elapsed/limit)``, floored at 0 and capped at 100."""
    if time_limit_s <= 0:
        return 0.0
    return _clamp(100.0 * (1.0 - elapsed_ms / (time_limit_s * 1000.0)))


def cost_axis(cost_usd: float, budget_usd: float) -> float:
    """``100 × (1 − min(cost, budget)/budget)``; a zero budget scores 100."""
    if budget_usd <= 0:
        return 100.0
    spent = max(0.0, min(cost_usd, budget_usd))
    return _clamp(100.0 * (1.0 - spent / budget_usd))


@dataclass(frozen=True, slots=True)
class Score:
    """One run's score. ``final`` is out of 100; the three ``*_points`` add up to it."""

    quality: float
    speed: float
    cost: float
    final: float
    correct_points: float
    speed_points: float
    cost_points: float
    scoring_mode: str = SCORING_MODE

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "weights": {"base": W_BASE, "speed": W_SPEED, "cost": W_COST}}


def compute_score(
    *, correct: bool, elapsed_ms: float, time_limit_s: float, cost_usd: float, budget_usd: float
) -> Score:
    """Score one finished run. A wrong or missing answer scores 0 on every axis."""
    if not correct:
        return Score(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    quality = 100.0
    speed = speed_axis(elapsed_ms, time_limit_s)
    cost = cost_axis(cost_usd, budget_usd)
    final = round(quality * (W_BASE + W_SPEED * speed / 100.0 + W_COST * cost / 100.0), 1)
    correct_points = round(quality * W_BASE, 1)
    speed_points = round(quality * W_SPEED * speed / 100.0, 1)
    return Score(
        quality=quality,
        speed=round(speed, 1),
        cost=round(cost, 1),
        final=final,
        correct_points=correct_points,
        speed_points=speed_points,
        # The remainder, so the three displayed parts always add up to ``final``.
        cost_points=round(final - correct_points - speed_points, 1),
    )
