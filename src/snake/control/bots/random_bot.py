"""The floor baseline."""

import numpy as np

from ..seat_info import SeatInfo
from ._nav import BodyTrail, head_position, turnable_directions


class RandomBot:
    """Moves at random; the floor every other bot must beat.

    Picks uniformly among the directions that are not a 180 into its own neck, and looks at the
    board for nothing else -- walls and bodies included. The neck is the one thing a frame does not
    show, so it keeps a ``BodyTrail`` for it.
    """

    name = "random"

    def __init__(self, info: SeatInfo):
        self.info = info
        self.trail = BodyTrail()
        self.reset()

    def decide(self, obs: np.ndarray) -> int:
        self.trail.update(obs, head_position(obs))
        options = turnable_directions(self.trail.back)
        return options[int(self.rng.integers(len(options)))]

    def reset(self) -> None:
        """Replay the stream this seat started with, so a new round is reproducible."""
        self.rng = np.random.default_rng(self.info.seed)
        self.trail.reset()


__all__ = ["RandomBot"]
