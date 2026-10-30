"""The two seams that keep a display and a keyboard out of the cadence.

``RealtimeRunner`` owns the clock and nothing else. What it draws to and what it reads from are
protocols, so the loop can be tested with a scripted input and a recording renderer -- no window,
no display, and no ``pygame`` imported. That is not a second UI kept "just in case": it is the
only way a test can assert that the runner ticks at the requested rate, and it is what keeps
``import snake.runner`` free of pygame for a training run that never opens a window.

Both protocols are deliberately small. A renderer is told what to draw and never asked anything;
an input source is drained and never blocks. Anything that waits is cadence, and cadence lives in
the runner.

Actions do not travel through the runner at all. An input source latches them straight into the
relay it drives (``game.controls[seat].set_action``), exactly as an env caller or a worker thread
would; the runner never holds a copy. ``RelayControl`` already *is* a one-slot buffer with
last-write-wins semantics, and a second buffer in the runner -- staging keypresses until the
tick -- would only be a place for them to get lost. It was, once.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Intent:
    """What an input source has to tell the *runner* -- only the two things that are cadence.

    Steering is not in here: a source latches it into the seat itself. Quit and restart are the
    runner's business because they change what round is being played, not how a seat moves.
    """

    quit: bool = False
    restart: bool = False

    def merged_with(self, other: "Intent") -> "Intent":
        """Combine two sources' intents from the same poll."""
        return Intent(quit=self.quit or other.quit, restart=self.restart or other.restart)


@runtime_checkable
class InputSource(Protocol):
    """A non-blocking feeder for one or more relay seats.

    ``seats`` is declared rather than inferred: a source that drives three seats but names two
    is exactly the "wired N, fed N-1" bug the runner's check exists to catch, and it can only
    be caught if the source says what it means to drive. The declaration is the *only* thing the
    runner learns about steering -- the actions themselves go from ``poll`` straight into
    ``game.controls[seat].set_action`` and never pass through the runner.
    """

    seats: tuple[int, ...]

    def poll(self) -> Intent:
        """Drain whatever has arrived: latch any steering into the seats this source drives and
        return what is left for the runner (quit, restart). Must not block."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class Renderer(Protocol):
    """Somewhere to draw a round. Told, never asked."""

    def draw(self, game, result) -> None:
        """Draw the current board. ``result`` is the ``TickResult`` just produced, or ``None``
        for the opening frame."""
        ...

    def draw_game_over(self, game, summary) -> None:
        """Draw the end-of-round state. The runner keeps polling for restart/quit afterwards."""
        ...

    def close(self) -> None: ...


class NullRenderer:
    """Draws nothing. The default, so a runner is useful headless -- tournaments, tests, replays."""

    def draw(self, game, result) -> None:
        pass

    def draw_game_over(self, game, summary) -> None:
        pass

    def close(self) -> None:
        pass


__all__ = ["InputSource", "Intent", "NullRenderer", "Renderer"]
