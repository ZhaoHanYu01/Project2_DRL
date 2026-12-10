"""Food-seeking bot."""

import numpy as np

from ..seat_info import SeatInfo
from ._nav import (
    BodyTrail,
    bfs_first_step,
    doomed_direction,
    food_mask,
    head_position,
    passable_mask,
    relative_action,
    safe_directions,
)


class GreedyBot:
    """Runs the shortest path to the nearest food; maximises meals per tick alive.

    Breadth-first, so it routes around bodies; with no food reachable it takes any safe move. It
    has no notion of space and follows food into pockets it cannot leave: it eats fast and dies
    young. Its ``BodyTrail`` is there only for its heading, which a grid does not show.
    """

    name = "greedy"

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
        self.trail.update(obs, head)
        safe = safe_directions(self.trail.back, mask, head)
        if not safe:
            return doomed_direction(self.trail.back)

        step = bfs_first_step(mask, head, food_mask(obs), safe)
        if step is not None:
            return step
        # No food reachable: keep moving somewhere survivable.
        return safe[int(self.rng.integers(len(safe)))]

    def reset(self) -> None:
        """Replay the stream this seat started with, so a new round is reproducible."""
        self.rng = np.random.default_rng(self.info.seed)
        self.trail.reset()


__all__ = ["GreedyBot"]
