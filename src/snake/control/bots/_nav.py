"""Grid navigation shared by the shipped bots.

Everything here reads one grid, the board as it stands: the newer of the two an observation
holds, ``obs[-1]`` -- exactly what a student's agent is handed -- and the bots have no back
channel to the board, which is what keeps "beat the greedy bot" a fair benchmark. The shipped
bots read no more than that grid, so what it does not show, a bot remembers: its heading and its
tail come from ``BodyTrail``.

Everything here thinks in directions on the board, because a search does. A seat answers relative
to its heading (``control.actions``), so the last thing a bot does is ``relative_action``.
"""

import itertools
from collections import deque

import numpy as np

from ...core.constants import DX, DY, N_DIRECTIONS
from ..actions import FORWARD, from_direction
from ..observation import (
    OBS_FOOD,
    OBS_OPP_HEAD,
    OBS_SELF_BODY,
    OBS_SELF_HEAD,
    PASSABLE,
)

# Plain tuples rather than the numpy arrays from core: these are indexed in tight scalar loops,
# where numpy element access costs far more than the arithmetic (see CLAUDE.md on tiny arrays).
_DY = tuple(int(v) for v in DY)
_DX = tuple(int(v) for v in DX)


def head_position(grid: np.ndarray) -> tuple[int, int]:
    """Where the viewer's head is. Raises if the viewer is not on the board."""
    if grid.ndim != 2:
        raise ValueError(
            f"expected one grid, (height, width), and got an array of shape {grid.shape}: an "
            "observation holds the last two grids, and the board as it stands is obs[-1]"
        )
    ys, xs = np.nonzero(grid == OBS_SELF_HEAD)
    if ys.size == 0:
        raise ValueError(
            "this observation has no SELF_HEAD: its viewer is dead, and a dead snake's body is "
            "indistinguishable from any other obstacle. Game.tick() stops polling a dead seat, "
            "and a caller driving an ExternalControl must too."
        )
    if ys.size != 1:
        raise ValueError(f"expected exactly one SELF_HEAD cell in the observation, found {ys.size}")
    return int(ys[0]), int(xs[0])


def own_length(grid: np.ndarray) -> int:
    """The viewer's length: every cell of its own, head included."""
    return int(np.count_nonzero(grid == OBS_SELF_BODY)) + int(
        np.count_nonzero(grid == OBS_SELF_HEAD)
    )


def passable_mask(grid: np.ndarray) -> np.ndarray:
    """Cells a snake may move onto: empty or food.

    Tails count as blocked. Entering a vacating tail is legal in the rules, but the observation
    does not mark tails, so bots built on this view forgo those moves rather than guess.
    """
    mask = grid == PASSABLE[0]
    for code in PASSABLE[1:]:
        mask |= grid == code
    return mask


def food_mask(grid: np.ndarray) -> np.ndarray:
    return grid == OBS_FOOD


def turnable_directions(back: tuple[int, ...]) -> list[int]:
    """Directions that are not an outright suicide: none of ``back``, a ``BodyTrail``'s.

    A 180 into one's own neck is fatal. A length-1 snake has no neck and may reverse freely. Should
    ``back`` exclude everything -- a trail lost to a gap, the head boxed in by its own body -- all
    four are returned: one of them is the neck, but nobody knows which.
    """
    return [d for d in range(N_DIRECTIONS) if d not in back] or list(range(N_DIRECTIONS))


def safe_directions(back: tuple[int, ...], mask: np.ndarray, head: tuple[int, int]) -> list[int]:
    """Turnable directions whose target cell is on the board and not fatal."""
    height, width = mask.shape
    hy, hx = head
    safe = []
    for d in turnable_directions(back):
        y, x = hy + _DY[d], hx + _DX[d]
        if 0 <= y < height and 0 <= x < width and mask[y, x]:
            safe.append(d)
    return safe


def bfs_first_step(
    mask: np.ndarray,
    head: tuple[int, int],
    targets: np.ndarray,
    allowed: list[int],
) -> int | None:
    """First step of a shortest path from ``head`` to any target cell, or ``None`` if unreachable.

    Breadth-first over ``mask``, so the route goes around bodies rather than through them --
    which is the whole difference between this and steering by Manhattan distance. The first
    step is restricted to ``allowed``; ties break toward the lowest direction index, so the
    result is deterministic.
    """
    if not targets.any():
        return None
    height, width = mask.shape
    hy, hx = head
    # Nested lists rather than the arrays: the loop reads one cell at a time, which costs several
    # times as much through numpy. ``free`` is a copy, and a cell leaves it when it is visited.
    free, wanted = mask.tolist(), targets.tolist()
    queue: deque[tuple[int, int, int]] = deque()  # a cell, and the first step that led to it

    for d in allowed:
        y, x = hy + _DY[d], hx + _DX[d]
        if 0 <= y < height and 0 <= x < width and free[y][x]:
            if wanted[y][x]:
                return d
            free[y][x] = False
            queue.append((y, x, d))

    while queue:
        y, x, came_from = queue.popleft()
        for d in range(N_DIRECTIONS):
            ny, nx = y + _DY[d], x + _DX[d]
            if 0 <= ny < height and 0 <= nx < width and free[ny][nx]:
                if wanted[ny][nx]:
                    return came_from
                free[ny][nx] = False
                queue.append((ny, nx, came_from))
    return None


def reachable_area(mask: np.ndarray, start: tuple[int, int]) -> int:
    """How many cells are reachable from ``start``, counting it.

    Deliberately pessimistic: the snake's own tail will move out of the way as it travels, so a
    corridor it could actually thread reads as smaller than it is. Better to refuse a survivable
    pocket than to enter a fatal one.
    """
    height, width = mask.shape
    sy, sx = start
    seen = np.zeros((height, width), dtype=bool)
    seen[sy, sx] = True
    stack = [(sy, sx)]
    count = 0
    while stack:
        y, x = stack.pop()
        count += 1
        for d in range(N_DIRECTIONS):
            ny, nx = y + _DY[d], x + _DX[d]
            if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack.append((ny, nx))
    return count


def area_after_move(mask: np.ndarray, head: tuple[int, int], d: int) -> int:
    """Free area still reachable once the head has stepped in direction ``d``."""
    return reachable_area(mask, (head[0] + _DY[d], head[1] + _DX[d]))


def contested(grid: np.ndarray, head: tuple[int, int], d: int) -> bool:
    """Whether an opponent's head could also enter the cell ``d`` leads to: a head-on, fatal to both.

    The observation cannot say where an opponent will turn, so every cell next to its head counts.
    """
    height, width = grid.shape
    y, x = head[0] + _DY[d], head[1] + _DX[d]
    for e in range(N_DIRECTIONS):
        ny, nx = y + _DY[e], x + _DX[e]
        if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == OBS_OPP_HEAD:
            return True
    return False


def _own_body_around(grid: np.ndarray, head: tuple[int, int]) -> tuple[int, ...]:
    """The directions from ``head`` into one of the viewer's own body cells."""
    height, width = grid.shape
    hy, hx = head
    return tuple(
        d
        for d in range(N_DIRECTIONS)
        if 0 <= hy + _DY[d] < height
        and 0 <= hx + _DX[d] < width
        and grid[hy + _DY[d], hx + _DX[d]] == OBS_SELF_BODY
    )


class BodyTrail:
    """A snake's own body, head first, remembered from where its head has been.

    A grid marks heads but not tails, so it cannot say which end of a body moves next, and the
    grid of the tick before does not give the order of a body either. The trail can: a round starts with a straight snake behind the head
    (``core.state``), so a fresh trail -- after construction or ``reset()`` -- is that straight
    line, and every later update adds the new head and drops what the length no longer covers.
    Only the viewer's own observations are used: any agent can keep the same trail.

    **Every update checks the trail against the grid**, and a trail that no longer fits is
    rebuilt from the head alone. Fitting means a path of distinct, adjacent cells from the head
    through the viewer's own body cells. That check is what replaces being told the tick: a seat
    that missed ticks under a float deadline (the only way to miss one) appends its new head to a
    history with a hole in it, and the hole shows -- the cell its tail vacated meanwhile is no
    longer body, and the previous head it remembers is not next to the new one. In a round
    without a gap the trail is the body, cell for cell, so the check never fires.

    It is a check, not a proof: a trail can fit the grid and still be wrong, when the body's cells
    admit a second path from the head (a snake coiled into a block, after a gap of the right
    length). A seat that drops decisions accepts that, as it accepts going forward meanwhile;
    a ``deadline=None`` seat never sees a gap.

    ``update`` returns the trail when it accounts for the whole body, otherwise ``None`` -- after
    a rebuild, until the head has travelled a body length, or on a board that did not start
    straight. It also leaves ``back``: the direction a 180 would take, which is the heading a
    frame does not show. The neck is the previous head, so this is exact from the second cell of
    the trail on -- in every round without a gap, from the opening. Right after a rebuild it is
    every direction into the snake's own body, one of which is the neck; at length 1 it is empty.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._cells: deque[tuple[int, int]] = deque()
        self.back: tuple[int, ...] = ()

    def update(self, grid: np.ndarray, head: tuple[int, int]) -> deque | None:
        length = own_length(grid)
        if not self._cells:  # fresh, and never empty after an update: the head is always in it
            # Straight behind the head, so the neck alone says where the body runs.
            around = _own_body_around(grid, head)
            by, bx = (_DY[around[0]], _DX[around[0]]) if len(around) == 1 else (0, 0)
            n = length if len(around) == 1 else 1
            self._cells = deque((head[0] + by * k, head[1] + bx * k) for k in range(n))
        else:
            self._cells.appendleft(head)
        while len(self._cells) > length:
            self._cells.pop()
        if not self._fits(grid):
            self._cells = deque([head])

        if len(self._cells) >= 2:
            neck = self._cells[1]
            self.back = tuple(
                d for d in range(N_DIRECTIONS) if (head[0] + _DY[d], head[1] + _DX[d]) == neck
            )
        else:
            self.back = _own_body_around(grid, head)
        return self._cells if len(self._cells) == length else None

    def _fits(self, grid: np.ndarray) -> bool:
        """Whether the trail could be the body the grid shows: distinct cells, each next to the
        one before, every one after the head a body cell of the viewer's own."""
        height, width = grid.shape
        cells = self._cells
        py, px = cells[0]
        for y, x in itertools.islice(cells, 1, None):
            if abs(y - py) + abs(x - px) != 1:
                return False
            if not (0 <= y < height and 0 <= x < width and grid[y, x] == OBS_SELF_BODY):
                return False
            py, px = y, x
        return len(set(cells)) == len(cells)


def enter_own_tail(mask: np.ndarray, body: deque | None) -> None:
    """Mark the viewer's own tail passable in ``mask``: it vacates this tick, and is never food.

    Not at length 2, where the tail is the neck and entering it is a fatal 180.
    """
    if body is not None and len(body) >= 3:
        mask[body[-1]] = True


def keeps_tail(grid: np.ndarray, mask: np.ndarray, body: deque, d: int) -> bool:
    """Whether the tail is still reachable once the head has stepped in direction ``d``.

    A snake that can reach its tail can follow it for as long as nothing else moves in the way,
    which makes this a survival rule rather than a guess about room.
    """
    if len(body) < 2:
        return True
    start = (body[0][0] + _DY[d], body[0][1] + _DX[d])
    tail = body[-1] if grid[start] == OBS_FOOD else body[-2]  # a meal keeps the tail put
    after = mask.copy()
    after[start] = False
    after[tail] = True
    targets = np.zeros_like(mask)
    targets[tail] = True
    return bfs_first_step(after, start, targets, list(range(N_DIRECTIONS))) is not None


def doomed_direction(back: tuple[int, ...]) -> int:
    """A turnable direction to die in, when every move is fatal. Deterministic on purpose."""
    return turnable_directions(back)[0]


def relative_action(direction: int, back: tuple[int, ...]) -> int:
    """The action that takes the snake in ``direction``: forward, or the turn that leads there.

    The heading is the way opposite the neck, so ``back``, a ``BodyTrail``'s, gives it away
    whenever it is a single direction -- which it is at every tick of a round without a gap.

    Otherwise the heading is lost and there is nothing to turn from: a trail just rebuilt beside
    several of the snake's own cells, or a lone head. The bot then goes forward, as any seat
    with nothing to say does. So does a ``direction`` back into the neck, which is no action; no
    bot here chooses it while it knows where its neck is.
    """
    if len(back) != 1:
        return FORWARD
    action = from_direction(direction, (back[0] + 2) % N_DIRECTIONS)
    return FORWARD if action is None else action


__all__ = [
    "BodyTrail",
    "area_after_move",
    "bfs_first_step",
    "contested",
    "doomed_direction",
    "enter_own_tail",
    "food_mask",
    "head_position",
    "keeps_tail",
    "own_length",
    "passable_mask",
    "reachable_area",
    "relative_action",
    "safe_directions",
    "turnable_directions",
]
