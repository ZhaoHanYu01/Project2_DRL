"""``AsyncBotControl`` -- a seat that thinks between ticks.

This is a latch, like ``RelayControl``, and it is the third way of filling one. ``HumanControl``
is filled by the window, ``ExternalControl`` by whoever is driving the env, and this one by a
worker thread that started deciding the moment the last step landed. ``Game`` cannot tell the
three apart: it walks one list and asks each seat the same two questions.

It is not a ``RelayControl`` subclass, though, and the reason is one layer up: the runner reads
``isinstance(c, RelayControl)`` as "this seat is fed from outside" and demands an ``InputSource``
for it. Nobody feeds this seat from outside -- it feeds itself -- so it would fail that check for
being exactly what it is. Composition says so; inheritance would lie.

Why it exists: ``BotControl`` runs ``decide`` inside the tick, which is right for the shipped bots
(~1 ms) and wrong for a seat that waits -- a policy on a GPU, an agent behind a socket, anything
in a subprocess. The realtime runner is asleep for ~121 ms of every 125 ms at 8 tps, and a seat
whose waiting happens in a worker uses that gap instead of stalling the clock.

**This is not a way to make a slow bot fast, and threads are the reason.** A worker only helps
where the bot's wait releases the GIL: a socket read, ``time.sleep``, a torch or numpy kernel in
C. A bot that is *computing* in pure Python holds the GIL for its whole decision, so four such
seats still share one core and the tick period is still the budget. Measured on this machine,
four seats at 40 ms each under an 8 tps runner:

* pure-Python bots -- synchronous holds 7.7 tps; async holds 7.9 tps but **drops ~90% of its
  decisions** to the deadline. It bought a smooth clock by not playing.
* bots that wait (``time.sleep``) -- synchronous collapses to 5.9 tps; async holds 8.00 tps with
  **nothing dropped**. That is the case this class is for.

With no idle time at all -- a tight ``Game.run()`` loop -- async is a few percent slower than
synchronous whatever the bot does, because a thread hop is pure cost and there is no gap to
overlap into.

Which wrapper a seat gets is an assembly decision, not a property of the bot: the same policy is
async with a deadline in human play and synchronous in the env.

``deadline`` is the whole trade. ``None`` blocks at the harvest, so the round is bit-identical to
the same bots behind ``BotControl``\\ s -- reproducibility, at the price of a slow bot stalling the
clock. A float takes whatever is ready and otherwise coasts on ``ACTION_NONE``: a smooth window,
and a round nobody can reproduce. You cannot have both, so the choice is made where the mode is
known and ``Game`` never learns of it.
"""

from concurrent.futures import Future, ThreadPoolExecutor, wait

import numpy as np

from ..core.constants import ACTION_NONE
from .control import PlayerControl, bot_error


class AsyncBotControl(PlayerControl):
    """A seat whose bot decides in a worker thread, started right after the previous step.

    One single-worker pool per control, deliberately. Not processes: bots hold ``Generator``\\ s
    and unpicklable policies, and threading the RNG through a fork would break reproducibility
    outright. Not a shared pool: a seat blocking on a ``deadline=None`` harvest could starve
    every other seat. One worker also means one job at a time, which is what keeps ``bot.rng``
    from ever being touched concurrently -- see ``_drain``.

    A missed deadline coasts on ``ACTION_NONE``, counts, and **cancels** the outstanding job. The
    late answer is never reused: it was computed from a board two ticks old, which is worse than
    carrying straight on, and reusing it would make the seat's behaviour depend on its own
    history. The cancel is what bounds the damage -- without it a bot slower than the period
    queues one job per tick forever, and the seat could never recover even after speeding up.
    An *occasionally* slow bot is answered again on the very next tick.

    ``misses`` counts this round, ``total_misses`` the control's whole life; ``reset`` clears
    only the first, so a player who restarts before quitting still sees the truth.
    """

    needs_observation = True  # it reads the board -- in start(), not in act()

    def __init__(self, index: int, bot, deadline: float | None = None):
        super().__init__(index)
        if deadline is not None:
            try:
                deadline = float(deadline)
            except (TypeError, ValueError):
                raise TypeError(
                    f"deadline must be a number of seconds or None, got {deadline!r}"
                ) from None
            if not deadline >= 0.0:  # catches NaN as well as negatives
                raise ValueError(f"deadline must be >= 0 seconds, got {deadline!r}")
        self.bot = bot
        self.deadline = deadline
        self.misses = 0
        self.total_misses = 0
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"snake-seat{index}")
        self._future: Future | None = None
        self._closed = False

    def start(self, obs: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError(f"{self!r} was closed; a closed seat cannot be started again")
        self._future = self._pool.submit(self.bot.decide, obs)

    def act(self) -> int:
        future, self._future = self._future, None
        if future is None:
            raise RuntimeError(
                f"{self!r} was asked to act without having been started; Game primes every "
                "observing seat after each step, so this means it was driven by hand"
            )
        # wait() rather than catching TimeoutError from result(): concurrent.futures.TimeoutError
        # *is* the builtin TimeoutError on every version this project supports, so a bot behind a
        # socket raising on a network stall would be filed as a deadline miss -- silently, which
        # is the one thing a missed decision must never be.
        done, _ = wait([future], timeout=self.deadline)  # None blocks; 0.0 takes what is ready
        if not done:
            future.cancel()  # drops it if it has not started; this is what bounds the backlog
            self.misses += 1
            self.total_misses += 1
            return ACTION_NONE
        try:
            return future.result()
        except Exception as exc:
            raise bot_error(self, self.bot, exc) from exc

    def reset(self) -> None:
        self._drain()
        self.misses = 0
        reset = getattr(self.bot, "reset", None)
        if reset is not None:
            reset()

    def _drain(self) -> None:
        """Block until no worker is inside ``bot.decide``, so the bot is safe to touch.

        The future this control holds is not necessarily the only outstanding job: after a miss
        an older one may still be running, unreferenced. Cancelling the held one and returning
        would leave ``bot.reset()`` racing ``bot.decide()`` on ``bot.rng`` -- the failure mode
        the single worker exists to prevent. A single-worker pool is FIFO, so blocking on a
        no-op submitted behind everything else proves everything else has finished.

        **The primed decision is dropped but not cancelled when ``deadline is None``.** ``Game``
        primes after every step, so at a ``reset()`` this control is always holding a decision
        nobody will harvest. Cancelling it would skip ``bot.decide`` entirely whenever the worker
        had not dequeued it yet -- so a stateful bot behind an async seat would draw one fewer
        random number than the same bot behind a ``BotControl``, and *whether* it did would be a
        race. That would break the one claim this class makes: ``deadline=None`` is bit-identical
        to synchronous play. So the job is left to run and only its answer is thrown away, which
        is exactly what ``BotControl.reset`` does. The barrier below still makes the wait exact,
        so nothing costs more than one decision's time.

        With a float deadline the cancel stays: bounding the backlog is that mode's whole point
        (a bot slower than the period would otherwise queue a job per tick forever), and a seat
        that drops decisions has already forfeited bit-identity.

        A hung bot hangs here. That is the same contract a hung synchronous bot has.
        """
        future, self._future = self._future, None
        if future is not None and self.deadline is not None:
            future.cancel()
        if not self._closed:
            self._pool.submit(lambda: None).result()

    def close(self) -> None:
        """Release the worker, and whatever the bot holds. Idempotent.

        Pool threads are non-daemon and joined at interpreter exit, so a bot that never returns
        would hang the process without this. ``cancel_futures`` drops anything queued; a job
        already running still has to finish on its own.

        A duck-typed ``bot.close()`` is called first, and the order is deliberate. ``shutdown``
        does not wait, so a worker may still be blocked inside ``decide`` -- and for a bot parked
        on a socket, closing that socket is the *only* thing that can free it. (Measured: closing
        a socket from another thread does not wake a blocked ``recv``; shutting it down does,
        which is why ``RemoteBot.close`` shuts down first.) The result it eventually returns has
        nowhere to go, which is fine; nobody is waiting for it.

        Note the asymmetry with ``reset``, which forwards to the bot only *after* ``_drain`` has
        proved no worker is inside it. ``close`` forwards precisely because it cannot wait: a
        bot that would need waiting for is the one case this exists to rescue.
        """
        self._closed = True
        self._future = None
        close = getattr(self.bot, "close", None)
        if close is not None:
            close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __repr__(self) -> str:
        return (
            f"AsyncBotControl(index={self.index}, bot={type(self.bot).__name__}, "
            f"deadline={self.deadline})"
        )


__all__ = ["AsyncBotControl"]
