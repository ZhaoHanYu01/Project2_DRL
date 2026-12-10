"""The one view of the board that every player gets.

Bots and students' agents consume *this* observation and nothing else: a bot's ``decide(obs)`` is
handed the very array ``SnakeEnv.step`` returns for that seat. Two code paths would drift, and a
shipped bot that saw more than a student does would turn "beat the greedy bot" into an unfair
benchmark.

An observation is the last two grids, ``(N_FRAMES, height, width)``: ``obs[1]`` is the board as
it stands and ``obs[0]`` the board one tick earlier, both as the same seat sees them. Every action
is relative to the snake's heading, and one grid does not show the heading of a snake curled up
beside its own head; the two together do, as the step its head took from the first to the second.
A round opens with both grids alike, the opening, where a straight snake's neck shows the
heading. What follows describes one grid.

``core``'s grid encodes snakes by absolute seat (``BODY_BASE + p``), so a policy in seat 0 and
the same policy in seat 2 would receive incompatible inputs. Here identity is canonical instead:
the viewer is always ``SELF``, everyone else is ``OPPONENT``. The alphabet is therefore fixed --
it does not grow with ``n_players`` -- at the cost of not being able to tell one opponent from
another, or which body belongs to which head.

Heads are marked because the raw grid cannot distinguish them (every body cell of player ``p`` is
the same value), which would leave a single frame unable to say which end of a snake moves.
Tails are deliberately *not* marked: entering a vacating tail is legal in the rules, but the
observation does not express it, so bots built on this view are conservative about tail cells.

The two grids are the whole observation. A seat finds its own length and who is still alive in
the newer one, its tail in its own history (the bots' ``BodyTrail``; two grids do not give the
order of a body), and its seat index in the ``SeatInfo`` it was built from. It is not told the
tick: an agent is not handed it in training either (it is ``info["tick"]``), and a seat that
missed ticks under a float deadline sees that its history no longer matches the grid, which is
all a ``BodyTrail`` needs. The two grids it is handed are consecutive ticks all the same: ``Game``
keeps them, not the seat.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.constants import BODY_BASE, EMPTY, FOOD, OBSTACLE
from ..core.state import GameState

# --- observation cell codes -------------------------------------------------------------
# A separate alphabet from ``core``'s, contiguous and non-negative on purpose: core's
# OBSTACLE = -1 would break the one-hot students reach for first (``np.eye(n)[grid]``) and
# force a Box(low=-1) on the env. Self/opponent codes do not exist in core anyway, so the
# alphabet was always going to diverge.
OBS_EMPTY = 0
OBS_FOOD = 1
OBS_OBSTACLE = 2
OBS_SELF_BODY = 3
OBS_SELF_HEAD = 4
OBS_OPP_BODY = 5
OBS_OPP_HEAD = 6
N_OBS_CODES = 7

OBS_CODE_NAMES = (
    "EMPTY",
    "FOOD",
    "OBSTACLE",
    "SELF_BODY",
    "SELF_HEAD",
    "OPP_BODY",
    "OPP_HEAD",
)

# Cells a snake may move onto. Everything else is fatal (or, for a tail, only *maybe* fatal --
# see the module docstring).
PASSABLE = (OBS_EMPTY, OBS_FOOD)

# An observation holds this many grids, the oldest first.
N_FRAMES = 2

# core's cell codes start at OBSTACLE, so the lookup table is indexed by ``value + _LUT_SHIFT``.
_LUT_SHIFT = -OBSTACLE


@dataclass(frozen=True)
class Frame:
    """What a view needs of the board at one tick, kept apart from the board.

    ``Board.step`` writes its grid in place, so a frame holds its own array: the grid's cells as
    indices into the builder's lookup table, copied when the frame is taken. ``heads`` maps every seat
    alive at that tick to the flat cell of its head. Nothing here is a seat's view yet, so one
    frame serves every seat.
    """

    cells: np.ndarray  # (height, width) of intp, core's grid + _LUT_SHIFT
    heads: dict[int, int]


class ObservationBuilder:
    """Builds observations for one board geometry.

    The lookup table is two-dimensional: row ``p`` reads a core cell value as player ``p`` sees
    it, so the *only* difference between two players' views is which body code maps to ``SELF``.
    That makes a whole tick's worth of observations one ``np.take`` over the grids rather than
    one remap per player plus a walk along each snake -- and it means no code here has to know
    how the ring buffer is laid out.

    Heads are then written in two indexed assignments: every living head is an opponent's head to
    everyone, and each viewer's own head overwrites its own row. Each grid of an observation gets
    the heads of its own tick: a seat that died in between still sees its own head in the older.

    The builder keeps nothing between calls. Whoever wants the board of a tick ago keeps its
    ``Frame`` (``Game`` does).
    """

    def __init__(self, n_players: int):
        self.n_players = n_players
        lut = np.empty((n_players, BODY_BASE + n_players + _LUT_SHIFT), dtype=np.int8)
        lut[:, OBSTACLE + _LUT_SHIFT] = OBS_OBSTACLE
        lut[:, EMPTY + _LUT_SHIFT] = OBS_EMPTY
        lut[:, FOOD + _LUT_SHIFT] = OBS_FOOD
        lut[:, BODY_BASE + _LUT_SHIFT :] = OBS_OPP_BODY
        for p in range(n_players):
            lut[p, BODY_BASE + p + _LUT_SHIFT] = OBS_SELF_BODY
        self._lut = lut

    def frame(self, state: GameState) -> Frame:
        """The board as it stands, for an observation built now or a tick later.

        The heads are read through ``tolist()`` and a plain loop: these arrays have four
        elements, where numpy's per-call overhead costs more than the work (see CLAUDE.md).
        """
        alive = state.alive.tolist()
        head_ptr = state.head_ptr.tolist()
        cell = state.bodies.item  # a Python int straight away: a third of indexing and int()
        heads = {p: cell(p, head_ptr[p]) for p in range(state.n_players) if alive[p]}
        # A copy, which the board's next step cannot reach, in the index type ``np.take`` works
        # in: handed the core's narrower integers it converts them at every call.
        cells = state.grid.astype(np.intp)
        cells += _LUT_SHIFT
        return Frame(cells, heads)

    @staticmethod
    def _cells(frames: Sequence[Frame]) -> np.ndarray:
        """The frames' cells in one block."""
        first = frames[0].cells
        cells = np.empty((len(frames), *first.shape), dtype=np.intp)
        for k, frame in enumerate(frames):
            cells[k] = frame.cells
        return cells

    def _views(self, frames: Sequence[Frame], lut: np.ndarray, seats: Sequence[int]) -> np.ndarray:
        """One block ``(len(seats), len(frames), height, width)``: row ``r`` is ``seats[r]``'s
        observation and ``lut`` holds its seats' rows of the table, in that order."""
        size = frames[0].cells.size
        views = np.take(lut, self._cells(frames), axis=1)
        flat = views.reshape(len(seats), -1)  # a view: the block is fresh and C-contiguous
        everyone, rows, own = [], [], []
        for k, frame in enumerate(frames):
            heads, offset = frame.heads, k * size
            everyone.extend(offset + head for head in heads.values())
            for r, p in enumerate(seats):
                if p in heads:
                    rows.append(r)
                    own.append(offset + heads[p])
        if everyone:
            flat[:, everyone] = OBS_OPP_HEAD  # everyone sees every living head as an opponent's
            if rows:
                flat[rows, own] = OBS_SELF_HEAD  # own row only
        return views

    def observe(self, frames: Sequence[Frame], me: int) -> np.ndarray:
        """One player's observation of ``frames``, the oldest first: an ``(len(frames), height,
        width)`` ``int8`` array of ``OBS_*`` codes, one grid per frame.

        A dead player's grid is well formed but has no ``SELF`` cells at all -- its corpse became
        anonymous obstacles -- so anything that looks for its own head has to check for one. In
        the observation of the tick it died in, the older grid still shows its snake.
        ``Game`` stops polling a dead seat, but a caller driving an ``ExternalControl`` has to
        notice on its own.
        """
        # The same two steps as `_views`, written out for one seat: the env asks for its own
        # seat's view at every step, and one row needs no two-dimensional indexing (half the time).
        size = frames[0].cells.size
        grids = np.take(self._lut[me], self._cells(frames))
        flat = grids.reshape(-1)  # a view: the array is fresh and C-contiguous
        everyone, own = [], []
        for k, frame in enumerate(frames):
            heads, offset = frame.heads, k * size
            everyone.extend(offset + head for head in heads.values())
            if me in heads:
                own.append(offset + heads[me])
        if everyone:
            flat[everyone] = OBS_OPP_HEAD
            if own:
                flat[own] = OBS_SELF_HEAD
        return grids

    def observe_all(
        self, frames: Sequence[Frame], *, seats: list[int] | None = None
    ) -> list[np.ndarray | None]:
        """Observations of ``frames`` for the requested seats (default: all), one grid remap for
        all of them.

        The result is indexed by seat and holds ``None`` for the seats dead in the newest frame
        and for seats not asked for. Passing only the seats that will read their view is how
        ``Game`` avoids building observations that a relaying control would drop unread.

        ``seats`` is keyword-only so that a call written for the old signature, which took the
        tick second, fails loudly instead of binding the tick to ``seats``.

        Each observation is a row of the block this allocates: it does not own its buffer,
        and two seats asked for together share a ``base``. Two properties make that safe, and
        both are now **threading invariants** rather than incidental -- ``Game`` hands these
        observations to worker threads that may still be reading them a tick later:

        * a fresh block is allocated on every call and never reused, so no later tick can
          overwrite a view somebody is still reading. Reusing a preallocated buffer here would
          be a correctness bug, not merely a failed optimisation;
        * the rows are disjoint, and the only writes happen in here, before this returns.

        The corollary for the caller is that an observation is read-only by contract. It is left
        writeable so a bot may flood-fill a copy without ceremony, but writing *through* it can
        corrupt a peer seat's view.
        """
        result: list[np.ndarray | None] = [None] * self.n_players
        if seats is None:
            seats, lut = list(range(self.n_players)), self._lut
        else:
            seats = list(seats)
            if not seats:
                return result
            lut = self._lut[seats]  # just the rows we need, in request order
        views = self._views(frames, lut, seats)
        living = frames[-1].heads
        for r, p in enumerate(seats):
            if p in living:
                result[p] = views[r]
        return result


def build_observation(state: GameState, me: int) -> np.ndarray:
    """One-off observation of a round that opens on ``state``: both grids show it. For tests and
    ad-hoc inspection; ``Game`` uses the builder and keeps the frame of the tick before."""
    builder = ObservationBuilder(state.n_players)
    frame = builder.frame(state)
    return builder.observe((frame,) * N_FRAMES, me)


__all__ = [
    "N_FRAMES",
    "N_OBS_CODES",
    "OBS_CODE_NAMES",
    "OBS_EMPTY",
    "OBS_FOOD",
    "OBS_OBSTACLE",
    "OBS_OPP_BODY",
    "OBS_OPP_HEAD",
    "OBS_SELF_BODY",
    "OBS_SELF_HEAD",
    "PASSABLE",
    "Frame",
    "ObservationBuilder",
    "build_observation",
]
