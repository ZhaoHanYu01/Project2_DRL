"""The one view of the board that every player gets.

Bots and students' agents consume *this* grid and nothing else: a bot's ``decide(obs)`` is handed
the very array ``SnakeEnv.step`` returns for that seat. Two code paths would drift, and a shipped
bot that saw more than a student does would turn "beat the greedy bot" into an unfair benchmark.

``core``'s grid encodes snakes by absolute seat (``BODY_BASE + p``), so a policy in seat 0 and
the same policy in seat 2 would receive incompatible inputs. Here identity is canonical instead:
the viewer is always ``SELF``, everyone else is ``OPPONENT``. The alphabet is therefore fixed --
it does not grow with ``n_players`` -- at the cost of not being able to tell one opponent from
another, or which body belongs to which head.

Heads are marked because the raw grid cannot distinguish them (every body cell of player ``p`` is
the same value), which would leave a single frame unable to say which end of a snake moves.
Tails are deliberately *not* marked: entering a vacating tail is legal in the rules, but the
observation does not express it, so bots built on this view are conservative about tail cells.

The grid is the whole observation. A seat finds its own length and who is still alive in it, its
heading and its tail in its own history (the bots' ``BodyTrail``), and its seat index in the
``SeatInfo`` it was built from. It is not told the tick: an agent is not handed it in training
either (it is ``info["tick"]``), and a seat that missed ticks under a float deadline sees that its
history no longer matches the grid, which is all a ``BodyTrail`` needs.
"""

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

# core's cell codes start at OBSTACLE, so the lookup table is indexed by ``value + _LUT_SHIFT``.
_LUT_SHIFT = -OBSTACLE


class ObservationBuilder:
    """Builds observations for one board geometry.

    The lookup table is two-dimensional: row ``p`` reads a core cell value as player ``p`` sees
    it, so the *only* difference between two players' views is which body code maps to ``SELF``.
    That makes a whole tick's worth of observations one ``np.take`` over the grid rather than one
    remap per player plus a walk along each snake -- and it means no code here has to know how the
    ring buffer is laid out.

    Heads are then written in two indexed assignments: every living head is an opponent's head to
    everyone, and each viewer's own head overwrites its own row.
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

    @staticmethod
    def _living_heads(state: GameState) -> tuple[list[int], list[int]]:
        """Living seats and their heads, as flat cell indices.

        Read through ``tolist()`` and a plain loop: these arrays have four elements, where numpy's
        per-call overhead costs more than the work (see CLAUDE.md).
        """
        alive = state.alive.tolist()
        head_ptr = state.head_ptr.tolist()
        bodies = state.bodies
        live, heads = [], []
        for p in range(state.n_players):
            if alive[p]:
                live.append(p)
                heads.append(bodies[p, head_ptr[p]])
        return live, heads

    def observe(self, state: GameState, me: int) -> np.ndarray:
        """One player's view: an ``(height, width)`` ``int8`` grid of ``OBS_*`` codes.

        A dead player's view is well formed but has no ``SELF`` cells at all -- its corpse became
        anonymous obstacles -- so anything that looks for its own head has to check for one.
        ``Game`` stops polling a dead seat, but a caller driving an ``ExternalControl`` has to
        notice on its own.
        """
        grid = np.take(self._lut[me], state.grid + _LUT_SHIFT)
        flat = grid.reshape(-1)  # a view: grid is a fresh C-contiguous array
        _, heads = self._living_heads(state)
        if heads:
            flat[heads] = OBS_OPP_HEAD
            if state.alive[me] == 1:
                flat[state.head_cell(me)] = OBS_SELF_HEAD
        return grid

    def observe_all(
        self, state: GameState, *, seats: list[int] | None = None
    ) -> list[np.ndarray | None]:
        """Views for the requested seats (default: all), one grid remap for all of them.

        The result is indexed by seat and holds ``None`` for the dead and for seats not asked
        for. Passing only the seats that will read their view is how ``Game`` avoids building
        observations that a relaying control would drop unread.

        ``seats`` is keyword-only so that a call written for the old signature, which took the
        tick second, fails loudly instead of binding the tick to ``seats``.

        Each observation is a row of the block this allocates: it does not own its buffer,
        and two seats asked for together share a ``base``. Two properties make that safe, and
        both are now **threading invariants** rather than incidental -- ``Game`` hands these
        observations to worker threads that may still be reading them a tick later:

        * a fresh block is allocated on every call and never reused, so no later tick can
          overwrite a view somebody is still reading. Reusing a preallocated buffer here would
          be a correctness bug, not merely a failed optimisation;
        * the rows are disjoint, and the only writes happen below, before this returns.

        The corollary for the caller is that an observation is read-only by contract. It is left
        writeable so a bot may flood-fill a copy without ceremony, but writing *through* it can
        corrupt a peer seat's view.
        """
        n = state.n_players
        result: list[np.ndarray | None] = [None] * n
        if seats is None:
            seats, lut = list(range(n)), self._lut
        else:
            seats = list(seats)
            if not seats:
                return result
            lut = self._lut[seats]  # just the rows we need, in request order

        live, heads = self._living_heads(state)
        grids = np.take(lut, state.grid + _LUT_SHIFT, axis=1)
        flat = grids.reshape(len(seats), -1)
        if heads:
            flat[:, heads] = OBS_OPP_HEAD  # everyone sees every living head as an opponent's
            head_of = dict(zip(live, heads))
            rows = [r for r, p in enumerate(seats) if p in head_of]
            if rows:
                flat[rows, [head_of[seats[r]] for r in rows]] = OBS_SELF_HEAD  # own row only
        for r, p in enumerate(seats):
            if state.alive[p] == 1:
                result[p] = grids[r]
        return result


def build_observation(state: GameState, me: int) -> np.ndarray:
    """One-off observation, for tests and ad-hoc inspection. ``Game`` uses the builder instead."""
    return ObservationBuilder(state.n_players).observe(state, me)


__all__ = [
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
    "ObservationBuilder",
    "build_observation",
]
