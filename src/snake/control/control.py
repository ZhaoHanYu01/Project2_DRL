"""``PlayerControl`` and its concrete kinds.

The load-bearing invariant of the whole project lives here: ``Game`` holds a homogeneous list of
these, and nothing below ``runner/`` can tell an RL agent from a shipped bot from a human. Every
mode is then just a different way of assembling controls and driving the cadence.

Every control answers the same two questions, in the same order. ``start(obs)`` runs right after a
board step and says "here is the board; decide for the next tick"; ``act()`` runs at the tick and
says "hand it over". A synchronous bot does all its work in ``start``; an asynchronous one returns
from ``start`` immediately and harvests in ``act``; a relay ignores ``start`` entirely, because
whatever it will return was latched into it from outside. That one shape is what lets a seat think
*between* ticks without ``Game`` learning anything about who is playing.

Two deliberate divergences from ``PlayerControl.hpp`` in the reference repo (``~/uni/bomberman_c``):

* ``act`` **returns** an action rather than returning ``void`` and pushing commands into its own
  player. Our step takes an action array, so the control layer has to be pure -- which also makes
  a control trivially unit-testable.
* ``start`` receives the seat's observation -- a fresh grid, not the mutable model. The reference
  hands every bot a non-const ``Board&``; a bot there could add objects to the board and cheat
  outright, and the only thing making that safe is that its one bot ignores the argument. Passing
  the very grid the env hands an agent is what makes "the bots see exactly what students see"
  enforceable rather than aspirational.
"""

from abc import ABC, abstractmethod

import numpy as np

from ..core.constants import ACTION_NONE, N_ACTIONS

# Distinguishes "never started" from "the bot returned None". A bot returning None must reach
# Game._validated and be reported as "must return an int action" naming the control, not
# swallowed by the not-started check.
_UNSTARTED = object()


def bot_error(control: "PlayerControl", bot, exc: BaseException) -> RuntimeError:
    """The message a failing bot deserves: which seat, which bot, what it raised.

    ``Game._validated`` names the control for a bad *return value*; a raise must be as good, so
    both bot-backed controls report through here. The original is kept as ``__cause__``.
    """
    return RuntimeError(
        f"{control!r}: {type(bot).__name__}.decide() raised {type(exc).__name__}: {exc}"
    )


class PlayerControl(ABC):
    """One seat's decision-maker. ``index`` is the seat, and it must match the position in
    ``Game``'s control list -- the list index *is* the player index throughout."""

    # Whether this control reads the board. Game hands every living control that does its fresh
    # view via start() right after each step; a control that does not -- a relay, whose decision
    # is made elsewhere and latched in -- is never started, and no observation is built for it.
    # On a tick with no bots in it, that skip is most of what the tick used to cost.
    needs_observation: bool = True

    def __init__(self, index: int):
        self.index = int(index)

    def start(self, obs: np.ndarray) -> None:
        """Begin deciding for the *next* tick from ``obs``, the board as it stands after the step
        just played.

        A synchronous control finishes here; an asynchronous one returns at once and finishes in
        ``act``. Only called when ``needs_observation`` is True. Default: nothing.

        Never raise from here. ``Game`` primes after the step, so a raise would escape ``tick()``
        with the board already advanced and the tick's result thrown away. Stash the failure and
        let ``act`` report it.
        """

    @abstractmethod
    def act(self) -> int:
        """Return this player's action for the tick about to be played.

        Nothing looks at the board here: it has not changed since ``start``, so there would be
        nothing new to see.
        """

    def reset(self) -> None:
        """Forget anything carried across ticks. Called when a round restarts."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(index={self.index})"


class BotControl(PlayerControl):
    """A seat driven by a shipped bot -- or by anything else with a ``decide(obs) -> int``.

    The bot is a separate object rather than folded into the control. The reference merges them
    (``BotPlayerControl`` decides and actuates in one call) and so has no seam for "swap the
    policy, keep the control"; that seam is what lets a student's trained policy be dropped into
    tournament mode as an opponent.

    It decides in ``start`` and holds the answer until ``act``. That is not a nicety: the board
    is identical at both points, so deciding early is free, and it is what makes an all-bot round
    bit-identical to the same round driven from outside.
    """

    def __init__(self, index: int, bot):
        super().__init__(index)
        self.bot = bot
        self._next = _UNSTARTED
        self._error: BaseException | None = None

    def start(self, obs: np.ndarray) -> None:
        try:
            self._next, self._error = self.bot.decide(obs), None
        except Exception as exc:  # noqa: BLE001 -- deliberately broad, and deliberately not
            # re-raised here: whatever a student's bot throws has to reach act(), because a
            # raise out of start() would escape tick() with the board already advanced.
            self._next, self._error = _UNSTARTED, exc

    def act(self) -> int:
        action, error = self._next, self._error
        self._next, self._error = _UNSTARTED, None
        if error is not None:
            raise bot_error(self, self.bot, error) from error
        if action is _UNSTARTED:
            raise RuntimeError(
                f"{self!r} was asked to act without having been started; Game primes every "
                "observing seat after each step, so this means it was driven by hand"
            )
        return action

    def reset(self) -> None:
        self._next, self._error = _UNSTARTED, None
        reset = getattr(self.bot, "reset", None)
        if reset is not None:
            reset()

    def __repr__(self) -> str:
        return f"BotControl(index={self.index}, bot={type(self.bot).__name__})"


class RelayControl(PlayerControl):
    """A seat whose decision is made elsewhere and handed in before the tick.

    Holds one pending action and consumes it on ``act``. This one-shot latch is what lets the
    same ``Game`` be caller-stepped or self-stepped without ``Game`` branching on who is playing.
    Nothing about the board reaches this decision, so there is nothing for ``start`` to do and no
    observation worth building -- hence ``needs_observation = False``, the one cost declaration
    ``Game`` acts on.

    An unfed latch coasts on ``ACTION_NONE`` rather than raising -- faithful to
    ``ExternalPlayerControl.cpp``, where unset is indistinguishable from an explicit no-op. The
    "caller forgot to latch" class of bug is caught one layer up, at the runner's arity check,
    which is where the reference puts it too.
    """

    needs_observation = False

    def __init__(self, index: int):
        super().__init__(index)
        self.pending = ACTION_NONE

    def set_action(self, action: int) -> None:
        """Latch the action for the next tick. Overwrites anything not yet consumed.

        This is the one door into a seat from outside ``Game`` -- a window, an env caller, a
        test double all come through here -- so a bad action is refused on the spot, where the
        stack trace still points at whoever latched it. ``Game`` validates again at the tick,
        but by then it can only name the seat, not the caller.
        """
        try:
            value = int(action)
        except (TypeError, ValueError):
            raise TypeError(
                f"{self!r} cannot latch {action!r}; an action must be an int in 0..{N_ACTIONS - 1}"
            ) from None
        if not 0 <= value < N_ACTIONS:
            raise ValueError(
                f"{self!r} cannot latch action {value}; actions must be in 0..{N_ACTIONS - 1} "
                "(0=UP, 1=RIGHT, 2=DOWN, 3=LEFT, 4=NONE)"
            )
        self.pending = value

    def act(self) -> int:
        action, self.pending = self.pending, ACTION_NONE
        return action

    def reset(self) -> None:
        self.pending = ACTION_NONE


class ExternalControl(RelayControl):
    """A seat driven from outside the process: an env caller, a tournament harness, a replay.

    The caller fetches its own view with ``Game.observe(seat)``, decides, latches with
    ``set_action``, then ticks. A human seat is the same latch fed by a keypress.
    """


class HumanControl(RelayControl):
    """A seat fed by a keypress.

    Adds nothing to the latch, and that is the point: a human differs from an env caller only
    in where the decision comes from, so the difference is a *role*, not a mechanism. ``Game``
    cannot tell this apart from an ``ExternalControl`` -- it does not even ask.

    The role earns its class one layer up: the runner cross-checks which relays it was told to
    drive, and ``HumanControl(index=0)`` in that error message says considerably more than a
    bare relay would. Its one-shot semantics are exactly right for a keyboard, too -- a keypress
    steers for one tick and then the snake carries on, rather than the key sticking.
    """


__all__ = [
    "BotControl",
    "ExternalControl",
    "HumanControl",
    "PlayerControl",
    "RelayControl",
    "bot_error",
]
