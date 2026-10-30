"""``Game`` -- the tick loop, and the place the architecture's central claim becomes executable.

``tick()`` loops over a homogeneous list of controls, asks each for an action, and applies one
board step. It never learns which seat is "the agent": a bot-only round and the same round driven
entirely through ``ExternalControl``s produce bit-identical states, which is what makes every mode
(single-agent env, multi-agent env, tournament, human play) a different way of *assembling*
controls rather than a branch in here.

The other half of the loop is ``_prime()``: right after every step -- and at construction, and
after every reset -- each living seat that reads the board is handed its fresh view and told to
start deciding for the next tick. The board does not change between a step and the following
tick, so this is the very observation ``act`` used to be handed, only earlier; what it buys is a
whole tick period of thinking time for a seat that needs it.
"""

from dataclasses import dataclass

import numpy as np

from ..core.board import Board
from ..core.constants import ACTION_NONE, N_ACTIONS
from .control import PlayerControl
from .observation import ObservationBuilder


@dataclass(frozen=True)
class TickResult:
    """What one tick produced. Every array is a copy.

    ``Board.step`` hands back views onto buffers it reuses next tick; resolving that hazard once,
    here, means no layer above has to remember to copy.
    """

    rewards: np.ndarray  # (n_players,) float64
    died: np.ndarray  # (n_players,) uint8
    ate: np.ndarray  # (n_players,) uint8
    alive: np.ndarray  # (n_players,) uint8
    tick: int  # the number of ticks played, after this one


class Game:
    """A board plus one control per seat.

    The control list is positional: ``controls[p]`` plays player ``p``, and that is load-bearing
    everywhere above. Dead players keep their seat in the list -- they are simply not asked to
    act -- so indices never shift mid-round.
    """

    def __init__(
        self,
        board: Board,
        controls: list[PlayerControl],
        max_ticks: int | None = None,
    ):
        if len(controls) != board.n_players:
            raise ValueError(
                f"board has {board.n_players} players but {len(controls)} controls were given"
            )
        for p, control in enumerate(controls):
            if control.index != p:
                raise ValueError(
                    f"controls[{p}] is {control!r}: a control's index must match its position "
                    "in the list, because the list index is the player index"
                )
        if max_ticks is not None and max_ticks < 0:
            raise ValueError(f"max_ticks must be >= 0, got {max_ticks}")

        self.board = board
        self.controls = list(controls)
        self.max_ticks = max_ticks
        self._builder = ObservationBuilder(board.n_players)
        # Seats whose control actually reads the board, and so gets an observation built and
        # start()ed after every step. Fixed for the life of the game.
        self._readers = [p for p, c in enumerate(self.controls) if c.needs_observation]
        # Reused so a tick allocates no action array.
        self._actions = np.full(board.n_players, ACTION_NONE, dtype=np.int64)
        # Constructing a Game runs every observing seat's first decision. That is what gives a
        # seat which needs time to answer the same window before tick 1 as before any other --
        # the runner already waits a full period before the first tick.
        self._prime()

    # --- driving ------------------------------------------------------------------------

    def tick(self) -> TickResult:
        """Collect every living control's action, advance the board one step, then prime the
        controls for the next tick."""
        if self.is_over():
            raise RuntimeError(
                "the round is over; call reset() before ticking again "
                f"(tick {self.board.tick_count}, {self.board.n_alive} alive)"
            )

        alive = self.board.state.alive.tolist()
        actions = self._actions
        for p, control in enumerate(self.controls):
            if not alive[p]:  # dead: kept in the list, not asked to act
                actions[p] = ACTION_NONE
            else:
                actions[p] = _validated(p, control, control.act())

        rewards, died, ate = self.board.step(actions)
        self._prime()
        return TickResult(
            rewards=rewards.copy(),
            died=died.copy(),
            ate=ate.copy(),
            alive=self.board.alive.copy(),
            tick=self.board.tick_count,
        )

    def run(self, max_ticks: int | None = None) -> int:
        """Tick until the round ends, returning how many ticks were played.

        This is the self-driven cadence in its simplest form. The real runners in the next layer
        add a clock, rendering and per-tick reporting on top of the same loop.
        """
        played = 0
        while not self.is_over() and (max_ticks is None or played < max_ticks):
            self.tick()
            played += 1
        return played

    def reset(self, seed: int | None = None) -> None:
        """Start a fresh round and clear anything the controls were holding."""
        self.board.reset(seed)
        for control in self.controls:
            control.reset()
        self._prime()  # after the resets, which would otherwise throw the primed decision away

    def _prime(self) -> None:
        """Hand every living observing seat the board as it now stands, so it can start deciding
        for the next tick.

        The state after step N *is* the state before step N+1, so this is the very observation a
        control used to be handed at that tick -- nothing here is stale, and moving every bot's
        decision here was bit-identical. It follows that nothing may touch ``board.state``
        between a step and the next ``tick()``: a control would then be answering from a board
        that no longer exists, silently and with no error anywhere.

        Deliberately unconditional -- no ``is_over()`` guard. Every seat that could be asked to
        act has been started, with no case analysis; the cost is one wasted decision at the end
        of a round a tick budget stopped. (``board.is_round_over()`` needs no guard either: it
        means nobody is alive, so ``wanted`` comes out empty.)
        """
        if not self._readers:  # an all-relay game builds no observation, ever
            return
        state = self.board.state
        alive = state.alive.tolist()  # four elements: a loop, not numpy (CLAUDE.md)
        wanted = [p for p in self._readers if alive[p]]
        if not wanted:
            return
        observations = self._builder.observe_all(state, seats=wanted)
        for p in wanted:
            self.controls[p].start(observations[p])

    # --- queries ------------------------------------------------------------------------

    def observe(self, p: int) -> np.ndarray:
        """Player ``p``'s current view. Public because the env needs it *after* a step."""
        return self._builder.observe(self.board.state, p)

    def is_over(self) -> bool:
        """No snake left, or the tick budget is spent.

        The budget matters because the round otherwise ends only when everyone is dead, and a
        lone survivor with room to circle never dies.
        """
        if self.board.is_round_over():
            return True
        return self.max_ticks is not None and self.board.tick_count >= self.max_ticks

    @property
    def tick_count(self) -> int:
        return self.board.tick_count

    def render(self) -> str:
        return self.board.render()


def _validated(p: int, control: PlayerControl, action) -> int:
    """Check a control's return value, naming the culprit.

    ``Board.step`` validates the action array too, but it can only report the raw numbers. A
    student whose bot returns ``None`` needs to be told *which* bot.
    """
    try:
        value = int(action)
    except (TypeError, ValueError):
        raise TypeError(
            f"{control!r} returned {action!r} for player {p}; "
            f"act() must return an int action in 0..{N_ACTIONS - 1}"
        ) from None
    if not 0 <= value < N_ACTIONS:
        raise ValueError(
            f"{control!r} returned action {value} for player {p}; "
            f"actions must be in 0..{N_ACTIONS - 1} (0=UP, 1=RIGHT, 2=DOWN, 3=LEFT, 4=NONE)"
        )
    return value


__all__ = ["Game", "TickResult"]
