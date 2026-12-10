"""The three actions a seat answers in, and their translation to and from the board's directions.

A seat steers its snake relative to the way the snake is heading: straight on, a quarter turn to
the left, a quarter turn to the right. That holds for every seat alike -- an agent, a shipped bot,
a key in the window, an agent in another process. Turning back is not among them: it would run
the head into the snake's own neck.

The board below (``core``) moves a snake in one of four directions fixed on the grid. ``Game``
translates at the tick, from the heading the board itself holds, so no seat has to be told which
way it is heading in order to be understood -- only in order to choose well, and that it reads
off its observations.

Whoever thinks in directions on the board (a bot searching for a path) converts where the action
leaves it, with ``from_direction``. The window does not: its keys are the turns themselves.
"""

from ..core.constants import ACTION_NONE, N_DIRECTIONS

FORWARD = 0
TURN_LEFT = 1
TURN_RIGHT = 2
N_SEAT_ACTIONS = 3
SEAT_ACTION_NAMES = ("forward", "left", "right")

# The board's directions run clockwise (UP, RIGHT, DOWN, LEFT), so a right turn is the next one
# and a left turn the one before. Indexed by action.
_QUARTER_TURNS = (0, 3, 1)
# The other way round, indexed by how many quarter turns clockwise a direction is from the heading.
_ACTION_FOR = (FORWARD, TURN_RIGHT, None, TURN_LEFT)


def direction_after(action: int, heading: int) -> int:
    """The direction a snake heading ``heading`` moves in once it has taken ``action``."""
    return (heading + _QUARTER_TURNS[action]) % N_DIRECTIONS


def to_core(action: int, heading: int) -> int:
    """``action`` in the board's own language: forward is its "keep the heading"."""
    if action == FORWARD:
        return ACTION_NONE
    return (heading + _QUARTER_TURNS[action]) % N_DIRECTIONS


def from_direction(direction: int, heading: int) -> int | None:
    """The action that moves a snake heading ``heading`` in ``direction``; ``None`` for the turn
    back, which no action is."""
    return _ACTION_FOR[(direction - heading) % N_DIRECTIONS]


def expected(action=None) -> str:
    """What an action may be, for an error message -- the same words wherever one is refused.

    Given the action that was refused, it adds a pointer for a caller who still names a direction
    on the board, as every seat did in Project 01.
    """
    text = "the actions are 0=forward, 1=left and 2=right, relative to the snake's heading"
    if action in (3, 4):
        text += (
            ". In Project 01 an action named a direction on the board (0=UP, 1=RIGHT, 2=DOWN, "
            "3=LEFT); that engine is kept at the git tag project-01, and here 0, 1 and 2 are "
            "turns as well, not directions"
        )
    return text


__all__ = [
    "FORWARD",
    "N_SEAT_ACTIONS",
    "SEAT_ACTION_NAMES",
    "TURN_LEFT",
    "TURN_RIGHT",
    "direction_after",
    "expected",
    "from_direction",
    "to_core",
]
