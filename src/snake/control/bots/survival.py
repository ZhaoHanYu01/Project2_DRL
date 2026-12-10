"""A bot that stays alive, and eats only when it cannot help it."""

import numpy as np

from ..observation import OBS_FOOD
from ..seat_info import SeatInfo
from ._nav import (
    _DX,
    _DY,
    BodyTrail,
    area_after_move,
    contested,
    doomed_direction,
    enter_own_tail,
    head_position,
    keeps_tail,
    own_length,
    passable_mask,
    relative_action,
    safe_directions,
)


class SurvivalBot:
    """Keeps its tail reachable and steers around food; maximises lifetime.

    It tracks its own tail (``BodyTrail``), avoids cells an opponent's head could also enter, and
    picks at random among the moves left -- food only if nothing else is safe, since every meal
    makes it longer. Before the trail knows the body, it keeps to moves with room for its length.
    """

    name = "survival"

    def __init__(self, info: SeatInfo):
        self.info = info
        self.trail = BodyTrail()
        self.reset()

    def decide(self, obs: np.ndarray) -> int:
        return relative_action(self._direction(obs[-1]), self.trail.back)

    def _direction(self, obs: np.ndarray) -> int:
        """The direction on the board to move in, from ``obs``, the board as it stands (one grid);
        ``decide`` answers with the turn that leads there."""
        mask = passable_mask(obs)
        head = head_position(obs)
        body = self.trail.update(obs, head)
        enter_own_tail(mask, body)
        safe = safe_directions(self.trail.back, mask, head)
        if not safe:
            return doomed_direction(self.trail.back)
        safe = [d for d in safe if not contested(obs, head, d)] or safe

        candidates = []
        if body is not None:
            candidates = [d for d in safe if keeps_tail(obs, mask, body, d)]
        if not candidates:
            areas = {d: area_after_move(mask, head, d) for d in safe}
            length = own_length(obs)
            roomy = [d for d in safe if areas[d] >= length]
            # If nothing is roomy enough, take the most room going -- ``max`` keeps the lowest
            # direction index on a tie, so the choice stays deterministic.
            candidates = roomy if roomy else [max(safe, key=lambda d: areas[d])]
        candidates = [
            d for d in candidates if obs[head[0] + _DY[d], head[1] + _DX[d]] != OBS_FOOD
        ] or candidates
        return candidates[int(self.rng.integers(len(candidates)))]

    def reset(self) -> None:
        """Replay the stream this seat started with, so a new round is reproducible."""
        self.rng = np.random.default_rng(self.info.seed)
        self.trail.reset()


__all__ = ["SurvivalBot"]
