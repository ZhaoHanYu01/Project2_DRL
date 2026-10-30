"""What the game tells a seat about the game, once, before the first question.

One record, handed to every seat the same way: ``make_bot(name, info)`` for a local bot,
``RemoteBot(path, info)`` for an agent in another process, and ``make_agent(info)`` inside that
process. It used to be two shapes -- the handshake told a remote agent six things and ``make_bot``
told a local bot one, its ``Generator`` -- so ``scripts/agent.py`` had to *adapt* between them and
could only claim that a bot which works locally works there nearly unchanged.

The asymmetry had a real cause worth keeping in mind, because it is what the record is *for*. A bot
is constructed before any observation exists. A local one could shrug that off: everything it might
have set up from -- the board size, the player count, its own identity -- arrives with its first
observation, so it defers and its ``__init__`` is one line. An agent in another process cannot:
it is built at the handshake, possibly loading a checkpoint, and it needs its shapes then. The
protocol therefore gave it a construction window with its own generous timeout (``make_agent`` runs
inside the game's ``connect_timeout``), and this record is what that window is spent on. Handing the
same one to a local seat gives it the same offer.

``budget`` is the one field an observation can never supply: how much wall time this seat has per
decision. It is the tick period where a clock exists (``scripts/play.py``) and ``None`` where the
caller paces the game (``SnakeEnv``) -- "as long as you like, nobody is waiting on a clock".
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SeatInfo:
    """The game, as one seat is told about it at construction.

    ``seat`` is the absolute index -- the only place a seat learns it, since an observation
    does not say -- and it is here **for logging and for the wire**. A policy that reads it is
    seat-dependent by construction, which is the failure the canonical observation encoding exists
    to prevent.

    Note ``==`` is not what it looks like: ``numpy``'s ``SeedSequence`` compares by identity, so two
    records built from equivalent seeds are unequal. Compare
    ``encode_seat_info(a) == encode_seat_info(b)`` instead -- that is what the wire does anyway.
    """

    seat: int
    width: int
    height: int
    n_players: int
    seed: np.random.SeedSequence | int | None = None  # a SeedSequence after __post_init__
    budget: float | None = None  # seconds per decision; None means the caller paces the game

    def __post_init__(self) -> None:
        """Make ``seed`` a real ``SeedSequence``, whatever it arrived as.

        Two normalisations, and both are about ``reset()`` meaning what it says:

        * ``None`` becomes ``SeedSequence()``, which is still concrete -- it draws ~128 bits of
          entropy once, at construction -- so ``default_rng(info.seed)`` repeats from then on. A
          bare ``None`` would draw fresh entropy on every call and make a "reset" silently mean
          "become a different bot", in exactly the games nobody bothered to seed;
        * an ``int`` becomes ``SeedSequence(int)``, which ``default_rng`` would have built anyway
          (verified: identical streams), so a convenience seed in a test is a record that can also
          go on the wire. Every ``SeatInfo`` is encodable, with no branch at the socket.
        """
        if self.seed is None:
            object.__setattr__(self, "seed", np.random.SeedSequence())
        elif not isinstance(self.seed, np.random.SeedSequence):
            object.__setattr__(self, "seed", np.random.SeedSequence(self.seed))

    @classmethod
    def for_board(cls, board, *, seat: int, seed=None, budget: float | None = None) -> "SeatInfo":
        """Take the board-shaped fields from the board itself, so they cannot disagree with it.

        The preferred constructor wherever a ``Board`` is in scope, which is every assembly site in
        this project. Spelling the dimensions out by hand is how a seat ends up being told about a
        20x20 board while it plays on a 10x10 one -- silently, since nothing below cross-checks.
        """
        return cls(
            seat=int(seat),
            width=int(board.width),
            height=int(board.height),
            n_players=int(board.n_players),
            seed=seed,
            budget=budget,
        )


__all__ = ["SeatInfo"]
