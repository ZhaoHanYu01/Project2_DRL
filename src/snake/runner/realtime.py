"""``RealtimeRunner`` -- the layer that owns the step cadence.

Everything below this knows how to play a tick; nothing below knows *when*. That is the whole
job here, and it is why the runner is the only layer that differs between modes: human play, a
tournament and an env are the same ``Game`` driven by three different clocks.

The runner never touches an action. An input source latches its steering straight into the
relay it drives, and the runner only learns *which* seats each source claims -- that is enough
for the one check CLAUDE.md parks at this layer, a consequence of ``RelayControl`` coasting
silently on ``ACTION_NONE`` when nobody feeds it:

* **the seat-roster check** -- every relay in the game is claimed by exactly one input source,
  and every claimed seat really is a relay. A caller that wires four external seats and feeds
  three gets a ``ValueError`` here instead of a round that runs and looks fine.

Note what the roster check is *not*: it is not a per-tick count of keypresses. A human who
presses nothing this frame has decided to carry straight on, and a poll that latched nothing is
that decision, not an omission. The bug worth catching is a seat with no source at all, and that
is a property of the assembly, so it is checked once, at construction.
"""

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ..control.control import RelayControl
from ..control.game import Game, TickResult
from .protocols import InputSource, Intent, NullRenderer, Renderer


@dataclass(frozen=True)
class RoundSummary:
    """What one round came to. Every array is a copy, as ``TickResult``'s are."""

    ticks: int
    reason: str  # "dead" | "round_over" | "tick_budget" | "quit"
    alive: np.ndarray  # (n_players,) uint8
    lengths: np.ndarray  # (n_players,) int64
    food_eaten: np.ndarray  # (n_players,) int64 -- the round's total, from the board
    scores: np.ndarray  # (n_players,) float64 -- the round's total, from the board


class RealtimeRunner:
    """Plays rounds at a steady wall-clock rate, latching whatever the inputs collected.

    ``stop_when_dead`` is how a termination rule is expressed without the runner learning what a
    human is. Human play and the single-agent env both pass the controlled seat and stop when it
    dies; a tournament passes nothing and gets "runs until no player is left alive" for free.
    ``Game`` still decides *whether* the round can continue -- this only decides when to stop
    watching it.

    ``now`` and ``sleep`` are injected so the loop can be driven by a virtual clock in tests:
    the tick rate is a claim worth asserting, and asserting it in real time would make the suite
    slow and flaky. The defaults are the real thing, so nothing about the shipped path changes.
    """

    def __init__(
        self,
        game: Game,
        renderer: Renderer | None = None,
        inputs: Iterable[InputSource] = (),
        *,
        tps: float = 8.0,
        stop_when_dead: Sequence[int] = (),
        next_seed: Callable[[], int | None] | None = None,
        now: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 1.0 / 120.0,
    ):
        if tps <= 0:
            raise ValueError(f"tps must be > 0, got {tps}")
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be > 0, got {poll_interval}")

        self.game = game
        self.renderer = NullRenderer() if renderer is None else renderer
        self.inputs = tuple(inputs)
        self.tps = float(tps)
        self.period = 1.0 / float(tps)
        self.poll_interval = float(poll_interval)
        self.next_seed = next_seed
        self.now = now
        self.sleep = sleep

        n = game.board.n_players
        for p in stop_when_dead:
            if not 0 <= p < n:
                raise ValueError(f"stop_when_dead names seat {p}, but the board has {n} players")
        self.stop_when_dead = tuple(int(p) for p in stop_when_dead)

        self._check_seat_roster()

    # --- construction-time validation ----------------------------------------------------

    def _check_seat_roster(self) -> None:
        """Cross-check the seats the inputs claim against the relays the game actually holds."""
        controls = self.game.controls
        n = len(controls)
        relays = {p for p, c in enumerate(controls) if isinstance(c, RelayControl)}
        claimed: dict[int, InputSource] = {}

        for source in self.inputs:
            seats = getattr(source, "seats", None)
            if seats is None:
                raise TypeError(
                    f"{source!r} has no 'seats': an input source must declare which seats it "
                    "drives, so that a seat nobody drives can be spotted"
                )
            for p in seats:
                if not 0 <= p < n:
                    raise ValueError(
                        f"{source!r} claims seat {p}, but the game has {n} seats (0..{n - 1})"
                    )
                if p not in relays:
                    raise ValueError(
                        f"{source!r} claims seat {p}, which is {controls[p]!r}. Only a "
                        "RelayControl can be fed from outside; a bot decides for itself and "
                        "would ignore everything latched into it."
                    )
                if p in claimed:
                    raise ValueError(
                        f"seat {p} is claimed by both {claimed[p]!r} and {source!r}; "
                        "each relay seat needs exactly one source, or they overwrite each other"
                    )
                claimed[p] = source

        unclaimed = sorted(relays - set(claimed))
        if unclaimed:
            named = ", ".join(f"{p} ({controls[p]!r})" for p in unclaimed)
            raise ValueError(
                f"no input source drives seat(s) {named}. An unfed relay coasts on ACTION_NONE "
                "instead of raising, so the round would run and look fine while that seat never "
                "steered -- which is why this is checked here rather than discovered later."
            )

    # --- driving -------------------------------------------------------------------------

    def run(self, rounds: int | None = None) -> RoundSummary:
        """Play until the user quits, or until ``rounds`` rounds have been played.

        Between rounds the game-over frame holds until someone restarts or quits, which is what
        makes ``r`` work. ``rounds`` is what a caller that is not a person passes so it never
        waits on that frame: a headless runner with no input sources plays exactly one round for
        the same reason -- there would be nobody to ask.

        Returns the last round's summary.
        """
        if rounds is not None and rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {rounds}")
        played = 0
        while True:
            summary = self._play_round()
            played += 1
            if summary.reason == "quit" or not self.inputs:
                return summary
            if rounds is not None and played >= rounds:
                return summary
            self.renderer.draw_game_over(self.game, summary)
            if self._await_choice() == "quit":
                return summary
            self._restart()

    def _play_round(self) -> RoundSummary:
        self.renderer.draw(self.game, None)
        # One full period before the first tick, so every tick is fed by a window of the same
        # length -- including the first. Ticking immediately would leave tick 1 the one tick no
        # source can contribute to: the opening frame would flash past unseen, and a relay that
        # needs time to produce an action (a remote agent, a policy on a GPU) could never be
        # ready for it, so seat 0's first move would always be the default heading.
        next_tick = self.now() + self.period
        # Polling is ~30x more frequent than ticking, so almost every poll lands between ticks.
        # Nothing has to be carried from one poll to the next: steering went straight into the
        # relays, where it waits for the tick, and quit/restart are acted on the poll they arrive.
        while True:
            intent = self._poll()
            if intent.quit:
                return self._summary("quit")
            if intent.restart:
                self._restart()
                self.renderer.draw(self.game, None)
                next_tick = self.now() + self.period  # a fresh round opens like the first
                continue
            if self.game.is_over():  # e.g. max_ticks=0: nothing to play at all
                return self._summary(self._reason_from_game())

            t = self.now()
            if t < next_tick:
                self.sleep(min(next_tick - t, self.poll_interval))
                continue

            result = self._advance()
            # Schedule from the last deadline so the rate does not drift, but never from behind:
            # after a stall (a dragged window, a swapped-out process) catching up would fire a
            # burst of ticks the player never saw and could not react to.
            next_tick = max(next_tick + self.period, t)

            reason = self._stop_reason(result)
            if reason is not None:
                return self._summary(reason)

    def _await_choice(self) -> str:
        """Hold on the game-over frame until someone restarts or quits.

        The waiting is cadence, so it belongs here; the renderer only draws the overlay.
        """
        while True:
            intent = self._poll()
            if intent.quit:
                return "quit"
            if intent.restart:
                return "restart"
            self.sleep(self.poll_interval)

    # --- the pieces ----------------------------------------------------------------------

    def _poll(self) -> Intent:
        """Let every source drain. Steering has already gone into the relays by the time a
        source returns; what comes back is only what the runner itself must act on."""
        intent = Intent()
        for source in self.inputs:
            intent = intent.merged_with(source.poll())
        return intent

    def _advance(self) -> TickResult:
        result = self.game.tick()
        self.renderer.draw(self.game, result)
        return result

    def _stop_reason(self, result: TickResult) -> str | None:
        # 'alive', not 'died': a watched seat that was already gone should not keep us here.
        for p in self.stop_when_dead:
            if not result.alive[p]:
                return "dead"
        return self._reason_from_game()

    def _reason_from_game(self) -> str | None:
        if self.game.board.is_round_over():
            return "round_over"
        if self.game.is_over():
            return "tick_budget"
        return None

    def _restart(self) -> None:
        """Start a fresh round. Without a ``next_seed`` this replays the same opening."""
        self.game.reset(None if self.next_seed is None else self.next_seed())

    def _summary(self, reason: str | None) -> RoundSummary:
        board = self.game.board
        return RoundSummary(
            ticks=board.tick_count,
            reason=reason or "quit",
            alive=board.alive.copy(),
            lengths=board.lengths.copy(),
            food_eaten=board.food_eaten.copy(),
            scores=board.scores.copy(),
        )


__all__ = ["RealtimeRunner", "RoundSummary"]
