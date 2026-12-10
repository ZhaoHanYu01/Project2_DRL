"""The advanced bot: it eats only what it can afford, and keeps the board it cannot eat yet.

Every rule here is a breadth-first search, several a decision, and that is the whole cost of the
bot. So a set of cells is one Python ``int``, a bit per cell, and a search advances a whole
frontier with four shifts. Visiting cells one by one through numpy, as this file used to, took
30 times as long on 20x20.
"""

import numpy as np

from ...core.constants import N_DIRECTIONS
from ..observation import (
    OBS_FOOD,
    OBS_OBSTACLE,
    OBS_OPP_HEAD,
    OBS_SELF_BODY,
    OBS_SELF_HEAD,
    PASSABLE,
)
from ..seat_info import SeatInfo
from ._nav import (
    _DX,
    _DY,
    BodyTrail,
    area_after_move,
    bfs_first_step,
    doomed_direction,
    food_mask,
    head_position,
    own_length,
    passable_mask,
    relative_action,
    turnable_directions,
)

MEAL_CANDIDATES = 3  # the nearest foods tried before giving up on eating this tick
TAIL_CLEARANCE = 2  # after a meal the tail must be this far away: adjacent is one growth from dead
ROOM_TO_ROAM = 2  # claim territory only where the room left is this many body lengths


class AdvancedBot:
    """Eats only meals it can survive, and otherwise claims board; it plays for the score.

    In order: take the shortest path to a food if a virtual snake following it can still reach its
    tail; else, with opponents, move to own the most cells it reaches first; else coil along the
    longest path to its own tail, which fills a small board. It avoids head-on cells throughout.
    Near the ceiling alone, and not optimal against others.
    """

    name = "advanced"

    def __init__(self, info: SeatInfo):
        self.info = info
        self.trail = BodyTrail()
        self._layout = _Layout((info.height, info.width))
        self.reset()

    def decide(self, obs: np.ndarray) -> int:
        return relative_action(self._direction(obs[-1]), self.trail.back)

    def _direction(self, obs: np.ndarray) -> int:
        """The direction on the board to move in, from ``obs``, the board as it stands (one grid);
        ``decide`` answers with the turn that leads there."""
        if obs.shape != self._layout.shape:
            self._layout = _Layout(obs.shape)
        layout = self._layout
        raw = layout.raw(obs)
        if raw.count(_HEAD) != 1:
            head_position(obs)  # raises, and says what is wrong with the observation
        at = raw.find(_HEAD)
        head = layout.cell(at)
        body = self.trail.update(obs, head)
        back = self.trail.back

        free = _cells(raw, _IS_PASSABLE)
        if body is not None and len(body) >= 3:
            free |= 1 << layout.index(body[-1])  # its own tail vacates this tick, and is never food
        steps = layout.steps
        safe = [d for d in turnable_directions(back) if free >> (at + steps[d]) & 1]
        if not safe:
            return doomed_direction(back)
        opponents = _cells(raw, _IS_OPP_HEAD)
        head_on = _around(opponents, layout.stride)  # where an opponent's head could move as well
        calm = [d for d in safe if not head_on >> (at + steps[d]) & 1] or safe
        if body is None:
            return self._untracked(obs, head, calm)

        position = _Position(layout, raw, at, free, opponents, calm, body)
        step = self._meal(position)
        if step is None and opponents:
            step = self._claim(position)
        if step is None:
            step = self._coil(position)
        if step is None:
            step = max(calm, key=position.area_after)
        return step

    def _meal(self, position):
        """First step towards the nearest food it can eat and still reach its tail, or ``None``."""
        foods = position.foods()
        self.rng.shuffle(foods)  # equally near foods are tried in a random order
        if not foods:
            return None
        dist = position.distances(foods)
        targets = [f for f in foods if f in dist]
        if position.opponents and targets:
            mine = [f for f in targets if position.before_them(f, dist[f])]
            targets = mine or targets
        for food in sorted(targets, key=dist.__getitem__)[:MEAL_CANDIDATES]:
            step, path, _ = position.shortest_path(food, dist[food])
            if position.affordable(path):
                return step
        return None

    def _claim(self, position):
        """The tail-keeping move that owns the most cells, or ``None`` if none has room."""
        best, best_step = -1, None
        for d in position.calm:
            if not position.keeps_tail(d):
                continue
            reach, owned = position.territory(d)
            if reach < ROOM_TO_ROAM * len(position.body):
                continue
            if owned > best:
                best, best_step = owned, d
        return best_step

    def _coil(self, position):
        """First step of the longest path it can find to its own tail, or ``None``."""
        if len(position.body) < 3:
            return None
        tail = position.layout.index(position.body[-1])
        dist = position.distances([tail])
        if tail not in dist:
            return None
        step, _, cells = position.shortest_path(tail, dist[tail])
        return position.stretched(step, cells)

    def _untracked(self, obs, head, calm):
        """Before the trail knows the body: flood fill for room, then the nearest food."""
        mask = passable_mask(obs)
        areas = {d: area_after_move(mask, head, d) for d in calm}
        length = own_length(obs)
        roomy = [d for d in calm if areas[d] >= length] or [max(calm, key=areas.get)]
        step = bfs_first_step(mask, head, food_mask(obs), roomy)
        return step if step is not None else roomy[int(self.rng.integers(len(roomy)))]

    def reset(self) -> None:
        """Replay the stream this seat started with, so a new round is reproducible."""
        self.rng = np.random.default_rng(self.info.seed)
        self.trail.reset()


def _table(*codes: int) -> bytes:
    """For ``bytes.translate``: ``1`` for these observation codes, ``0`` for every other."""
    return bytes(ord("1") if code in codes else ord("0") for code in range(256))


_IS_PASSABLE = _table(*PASSABLE)
_IS_FOOD = _table(OBS_FOOD)
_IS_OPP_HEAD = _table(OBS_OPP_HEAD)
_IS_SELF = _table(OBS_SELF_BODY, OBS_SELF_HEAD)
_HEAD = bytes([OBS_SELF_HEAD])
_FOOD = bytes([OBS_FOOD])


def _cells(raw: bytes, table: bytes) -> int:
    """The cells of ``raw`` whose code ``table`` selects, as a set: bit ``i`` is cell ``i``."""
    return int(raw.translate(table)[::-1], 2)


class _Layout:
    """Which bit is which cell, for one board shape.

    Cell ``(y, x)`` is bit ``(y + 1) * (width + 1) + x``: a spare row above the board and a spare
    column beside it, never passable. So a step off the board lands on a bit that is in no set of
    free cells, and no search checks a bound; the step up from the top row is still a bit >= 0.
    """

    def __init__(self, shape: tuple[int, int]):
        height, width = shape
        self.shape = shape
        self.size = height * width
        self.stride = width + 1
        self.steps = tuple(dy * self.stride + dx for dy, dx in zip(_DY, _DX))
        self.everything = (1 << ((height + 2) * self.stride)) - 1
        # The bot's own scratch grid, never an observation: those are shared and not written to.
        self._padded = np.full((height + 1, width + 1), OBS_OBSTACLE, dtype=np.int8)

    def raw(self, obs: np.ndarray) -> bytes:
        """The observation's codes, one byte per bit of this layout."""
        self._padded[1:, :-1] = obs
        return self._padded.tobytes()

    def index(self, cell: tuple[int, int]) -> int:
        return (cell[0] + 1) * self.stride + cell[1]

    def cell(self, index: int) -> tuple[int, int]:
        return index // self.stride - 1, index % self.stride


def _around(cells: int, stride: int) -> int:
    """Every neighbour of a set of cells (and whatever of the set neighbours itself)."""
    return (cells << 1) | (cells >> 1) | (cells << stride) | (cells >> stride)


def _levels(free: int, sources: int, stride: int) -> list[int]:
    """Breadth-first over ``free``: element ``k`` is the set of cells ``k`` steps from the nearest
    source. Sources need not be free themselves."""
    free &= ~sources
    levels = [sources]
    front = sources
    while True:
        front = ((front << 1) | (front >> 1) | (front << stride) | (front >> stride)) & free
        if not front:
            return levels
        free ^= front
        levels.append(front)


def _reaches(free: int, front: int, goal: int, stride: int) -> bool:
    """Whether a search over ``free`` that has got as far as ``front`` gets to ``goal``. ``free``
    holds only what the search has not visited yet."""
    while front:
        front = ((front << 1) | (front >> 1) | (front << stride) | (front >> stride)) & free
        if front & goal:
            return True
        free ^= front
    return False


class _Position:
    """One observation as sets of cells, with the searches the rules share run once.

    ``free`` already has the snake's own tail in it. Cells are indices of the layout, sets of
    them are ints.
    """

    def __init__(self, layout, raw, at, free, opponents, calm, body):
        self.layout = layout
        self.raw = raw
        self.at = at
        self.free = free
        self.opponents = opponents
        self.calm = calm
        self.body = body
        self.food = _cells(raw, _IS_FOOD)
        self._from_head = None
        self._beyond_them = None

    def foods(self) -> list[int]:
        """Every food, in reading order."""
        raw = self.raw
        found, i = [], raw.find(_FOOD)
        while i >= 0:
            found.append(i)
            i = raw.find(_FOOD, i + 1)
        return found

    def from_head(self) -> list[int]:
        """The levels of the search from the head, its first step one of the calm ones."""
        if self._from_head is None:
            steps = self.layout.steps
            first = self.free
            for d in range(N_DIRECTIONS):
                if d not in self.calm:
                    first &= ~(1 << (self.at + steps[d]))
            self._from_head = _levels(first, 1 << self.at, self.layout.stride)
        return self._from_head

    def distances(self, cells: list[int]) -> dict[int, int]:
        """Steps from the head to each of ``cells``; the ones out of reach are left out."""
        wanted = 0
        for cell in cells:
            wanted |= 1 << cell
        dist = {}
        for k, level in enumerate(self.from_head()):
            hit = level & wanted
            if hit and k:
                for cell in cells:
                    if hit >> cell & 1:
                        dist[cell] = k
        return dist

    def shortest_path(self, goal: int, length: int) -> tuple[int, list[int], int]:
        """The shortest path from the head to ``goal``, ``length`` steps away: its first
        direction, its cells after the head, and those cells and the head as a set.

        Of all shortest paths it is the one a cell-by-cell search trying up, right, down, left in
        that order would have found: the first in that order at its first step, then at its
        second, and so on. Which of them it is decides the meal that is affordable.
        """
        levels = self.from_head()
        stride = self.layout.stride
        # Backwards from the goal: of each level, the cells some shortest path passes through.
        on_way = [0] * (length + 1)
        on_way[length] = through = 1 << goal
        for k in range(length - 1, 0, -1):
            through = _around(through, stride) & levels[k]
            on_way[k] = through
        steps = self.layout.steps
        at = self.at
        path, cells, first = [], 1 << at, -1
        for k in range(1, length + 1):
            through = on_way[k]
            for d, step in enumerate(steps):
                if through >> (at + step) & 1:
                    at += step
                    if first < 0:
                        first = d
                    break
            path.append(at)
            cells |= 1 << at
        return first, path, cells

    def affordable(self, path: list[int]) -> bool:
        """Whether the snake, having followed ``path`` to its end, can still reach its own tail."""
        layout, body = self.layout, self.body
        taken = 0
        for cell in path:
            taken |= 1 << cell
        grown = (taken & self.food).bit_count()
        length = len(body) + grown
        if length >= layout.size:
            return True  # the board is full: nothing left to reach
        own = _cells(self.raw, _IS_SELF)
        given_up = len(path) - grown  # cells its tail has left behind by then
        if given_up < len(body):
            left = 0
            for i in range(1, given_up + 1):
                left |= 1 << layout.index(body[-i])
            snake = (own & ~left) | taken
            tail = layout.index(body[-given_up - 1])
        else:  # nothing of today's body is left: the snake lies on the path alone
            snake = 0
            for cell in path[-length:]:
                snake |= 1 << cell
            tail = path[-length]
        # The board as it would be without this snake, then with the snake it would be.
        free = ((self.free | own) & ~snake) | 1 << tail
        front = 1 << path[-1]
        for _ in range(TAIL_CLEARANCE - 1):  # a tail found this early is too near
            front = _around(front, layout.stride) & free
            if front >> tail & 1:
                return False
            free ^= front
        return _reaches(free, front, 1 << tail, layout.stride)

    def keeps_tail(self, d: int) -> bool:
        """Whether the tail is still reachable once the head has stepped in direction ``d``.

        A snake that can reach its tail can follow it for as long as nothing else moves in the
        way, which makes this a survival rule rather than a guess about room.
        """
        body = self.body
        if len(body) < 2:
            return True
        start = 1 << (self.at + self.layout.steps[d])
        end = body[-1] if start & self.food else body[-2]  # a meal keeps the tail where it is
        tail = 1 << self.layout.index(end)
        return _reaches((self.free & ~start) | tail, start, tail, self.layout.stride)

    def beyond_them(self) -> list[int]:
        """Element ``k`` is every cell no opponent reaches within ``k`` steps."""
        if self._beyond_them is None:
            everything, within = self.layout.everything, 0
            self._beyond_them = beyond = []
            for level in _levels(self.free, self.opponents, self.layout.stride):
                within |= level
                beyond.append(everything ^ within)
        return self._beyond_them

    def before_them(self, cell: int, steps: int) -> bool:
        """Whether ``cell``, ``steps`` away, is reached before any opponent could reach it."""
        beyond = self.beyond_them()
        return bool(beyond[min(steps, len(beyond) - 1)] >> cell & 1)

    def territory(self, d: int) -> tuple[int, int]:
        """After a step in direction ``d``: how many cells the head reaches, and how many of them
        before any opponent."""
        beyond = self.beyond_them()
        last = beyond[-1]
        stride = self.layout.stride
        front = 1 << (self.at + self.layout.steps[d])
        free = start = self.free & ~front
        owned, k, n = 0, 0, len(beyond)
        while front:
            owned += (front & (beyond[k] if k < n else last)).bit_count()
            front = ((front << 1) | (front >> 1) | (front << stride) | (front >> stride)) & free
            free ^= front
            k += 1
        return (start ^ free).bit_count() + 1, owned

    def stretched(self, d: int, used: int) -> int:
        """The first step of a path to the tail once it has been lengthened: a straight step
        becomes a three-step detour where two free cells beside it allow one, again and again.
        Not the longest path (that is NP-hard), but close on a grid.

        ``d`` is the path's first step and ``used`` its cells. Only the first step is ever
        taken, and only detours from the head change it, so those are the ones made here.
        """
        steps, free, at = self.layout.steps, self.free, self.at
        while True:
            for side in ((d + 1) % N_DIRECTIONS, (d + 3) % N_DIRECTIONS):
                pair = 1 << (at + steps[side]) | 1 << (at + steps[d] + steps[side])
                if free & pair == pair and not used & pair:
                    used |= pair
                    d = side
                    break
            else:
                return d

    def area_after(self, d: int) -> int:
        """Free area still reachable once the head has stepped in direction ``d``."""
        stride = self.layout.stride
        front = 1 << (self.at + self.layout.steps[d])
        free = start = self.free & ~front
        while front:
            front = ((front << 1) | (front >> 1) | (front << stride) | (front >> stride)) & free
            free ^= front
        return (start ^ free).bit_count() + 1


__all__ = ["AdvancedBot"]
