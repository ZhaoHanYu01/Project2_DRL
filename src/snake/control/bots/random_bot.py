"""The floor baseline."""

import numpy as np

from ..seat_info import SeatInfo
from ._nav import BodyTrail, head_position, relative_action, turnable_directions


class RandomBot:
    """Moves at random; the floor every other bot must beat.

    Picks uniformly among the directions that are not a 180 into its own neck, and looks at the
    board for nothing else -- walls and bodies included. The neck is the one thing a grid does not
    show, so it keeps a ``BodyTrail`` for it.
    """

    name = "random"

    def __init__(self, info: SeatInfo):
        self.info = info
        self.trail = BodyTrail()
        self.reset()

    def decide(self, obs: np.ndarray) -> int:
        return relative_action(self._direction(obs[-1]), self.trail.back)

    def _direction(self, obs: np.ndarray) -> int:
        """The direction on the board to move in, from ``obs``, the board as it stands (one grid);
        ``decide`` answers with the turn that leads there."""
        self.trail.update(obs, head_position(obs))
        options = turnable_directions(self.trail.back)
        return options[int(self.rng.integers(len(options)))]

    def reset(self) -> None:
        """Replay the stream this seat started with, so a new round is reproducible."""
        self.rng = np.random.default_rng(self.info.seed)
        self.trail.reset()


__all__ = ["RandomBot"]
