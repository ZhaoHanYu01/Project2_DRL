"""The single-agent Gymnasium adapter -- the cadence a caller owns.

``RealtimeRunner`` supplies a clock; here the caller *is* the clock. ``step`` latches the action
into the agent's ``ExternalControl`` and applies one ``Game.tick``, which is the whole of it: the
assembly below is ``scripts/play.py``'s, one relay plus N opponents, and nothing in
``control/`` learns that a seat belongs to a learner.

The runner is deliberately not reused. Its job is the clock, and there is no clock to own here --
its roster check would in fact refuse this assembly outright, because an ``ExternalControl`` with
no ``InputSource`` is exactly the mistake it exists to catch when a *runner* is driving.

Everything a student can configure is a constructor argument, and every source of randomness in a
round hangs off one seed. See ``reset`` for what that promises.

The reward is the game's own score for the agent's seat, as the core computes it: ``food_reward``
per meal, ``death_reward`` on dying (``+1``/``-10`` unless a game says otherwise). ``info["score"]``
is its running total for the episode, and ``info["events"]`` names what happened, so a wrapper can
shape the reward without the score ever depending on it. ``info["opponent_scores"]`` is every
other seat's running total, sorted highest first, for a wrapper that pays for the agent's rank.
"""

import os
from typing import ClassVar

import gymnasium
import numpy as np
from gymnasium import spaces

from ..control import (
    BOT_NAMES,
    BOT_REGISTRY,
    N_OBS_CODES,
    AsyncBotControl,
    BotControl,
    ExternalControl,
    Game,
    SeatInfo,
    make_bot,
)
from ..core import Board
from ..core.constants import DEATH_REWARD, DIRECTION_NAMES, FOOD_REWARD, N_DIRECTIONS
from .events import ATE, DIED

MAX_PLAYERS = 4  # the documented game: up to 3 opponents per round


class SnakeEnv(gymnasium.Env):
    """One seat of a multiplayer Snake round, played through Gymnasium.

    ``opponents`` fills the other seats and takes four kinds of thing:

    * a shipped bot's name (one of ``BOT_NAMES``: ``"random"``, ``"greedy"``, ``"survival"``),
      seeded from this env's own seed tree, so a round is reproducible;
    * a callable taking that seat's ``SeatInfo`` -- a class, or ``partial(RemoteBot, path)`` -- which
      is the shape the agent server has always used. The env builds it from the seed tree and
      rebuilds it on a seeded reset, so it is reproducible in a way a built object cannot be;
    * any object with ``decide(obs) -> int`` -- a student's trained policy handed in ready-made,
      which is the seam ``Bot`` being separate from ``BotControl`` exists to provide. Its randomness
      is its own business: the env cannot seed what it did not build;
    * a path to a Unix socket where an agent process is listening (anything containing a ``/``,
      or any ``os.PathLike``), played through ``AsyncBotControl`` with **no deadline** -- a float
      deadline drops decisions, and a reproducible env cannot afford that. Such a seat is seeded
      once, at the handshake; a later ``reset(seed=...)`` cannot reach into another process.

    ``env.unwrapped.game`` is the ``Game``, for anyone who wants to look at the round rather than
    only play it.
    """

    metadata: ClassVar[dict] = {"render_modes": ["human"], "render_fps": 8}

    def __init__(
        self,
        opponents=("greedy", "greedy", "greedy"),
        *,
        width: int = 20,
        height: int = 20,
        initial_length: int = 3,
        food_spawn_prob: float = 0.05,
        max_food: int | None = None,
        initial_food: int | None = None,
        max_length: int | None = None,
        food_reward: float = FOOD_REWARD,
        death_reward: float = DEATH_REWARD,
        max_ticks: int | None = 1000,
        agent_seat: int = 0,
        seed: int | None = None,
        render_mode: str | None = None,
        connect_timeout: float = 10.0,
        cell: int = 24,
    ):
        self._specs = tuple(opponents)
        n_players = 1 + len(self._specs)
        if n_players > MAX_PLAYERS:
            raise ValueError(
                f"{n_players} seats were asked for, but a round holds at most {MAX_PLAYERS} "
                f"(you plus {MAX_PLAYERS - 1} opponents)"
            )
        if not 0 <= agent_seat < n_players:
            raise ValueError(f"agent_seat {agent_seat} is out of range for {n_players} players")
        if max_ticks is not None and max_ticks < 1:
            raise ValueError(
                f"max_ticks must be at least 1 or None, got {max_ticks!r}; an episode that "
                "cannot play a tick has nothing to learn from"
            )
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"unknown render_mode {render_mode!r}; "
                f"available modes are {', '.join(self.metadata['render_modes'])}"
            )

        self.agent_seat = int(agent_seat)
        self.render_mode = render_mode
        self.n_players = n_players
        self._connect_timeout = float(connect_timeout)
        self._cell = int(cell)
        self._board_kwargs = {
            "width": width,
            "height": height,
            "n_players": n_players,
            "initial_length": initial_length,
            "food_spawn_prob": food_spawn_prob,
            "max_food": max_food,
            "initial_food": initial_food,
            "max_length": max_length,
            "food_reward": food_reward,
            "death_reward": death_reward,
        }

        self.observation_space = spaces.Box(
            low=0, high=N_OBS_CODES - 1, shape=(height, width), dtype=np.int8
        )
        # The four directions, and not the engine's fifth action. ACTION_NONE means "keep the
        # current heading", and the heading is in no observation (at length 1 the grid holds no
        # trace of it at all) -- so it is the one action whose effect the agent cannot read off
        # what it sees. It is also never needed: it always
        # does what one of the four directions does. The engine keeps it for seats that may have
        # nothing to say by the tick (an unfed relay, a missed deadline, a human's idle hands).
        self.action_space = spaces.Discrete(N_DIRECTIONS)

        self._window = None
        self._done = True  # nothing may be stepped before the first reset
        self._sow(seed)

        # Remote seats are tracked separately while the assembly is being built: each connects in
        # its own constructor, so a failure on the second must not leak the first -- there is no
        # control list holding it yet. Same shape as scripts/play.py.
        controls: list = []
        try:
            # The board first: SeatInfo.for_board reads the dimensions off it rather than being
            # told them again, so a seat cannot be handed a board it is not playing on. Its seed
            # is the opening's, read but not taken: this board is never played (step() refuses
            # until a reset), so the first reset() must still open on it. SnakeEnv(seed=N) then
            # reset() is the opening play.py --seed N shows, exactly as reset(seed=N) is.
            board = Board(seed=self._pending_seed, **self._board_kwargs)
            controls = self._build_controls(board)
            self.game = Game(board, controls, max_ticks=max_ticks)
        except BaseException:
            _close_all(controls)
            raise

    # --- assembly -----------------------------------------------------------------------------

    def _build_controls(self, board) -> list:
        """One control per seat: the agent's relay, and an opponent for every other seat."""
        controls: list = []
        for seat in range(self.n_players):
            if seat == self.agent_seat:
                controls.append(ExternalControl(seat))
            else:
                controls.append(self._opponent(self._spec_for(seat), self._seat_info(board, seat)))
        return controls

    def _seat_info(self, board, seat: int) -> SeatInfo:
        """The record this seat is built from -- the same one an agent process is handed.

        ``budget`` is None on purpose: the caller owns the cadence here, so nothing is waiting on
        a clock and an expensive opponent may take as long as the caller is willing to wait.
        """
        return SeatInfo.for_board(board, seat=seat, seed=self._bot_seqs[seat])

    def _opponent(self, spec, info: SeatInfo):
        """Build one opponent from its seat's record. Four shapes, and the order matters.

        A *class* answers ``hasattr(spec, "decide")`` just as its instances do, so factories have
        to be settled before built bots or ``MyBot`` would be filed as a bot that is really a
        class object.
        """
        seat = info.seat
        if _is_socket_path(spec):
            from ..remote import RemoteBot  # local: remote/ is not needed for a bot-only env

            # deadline=None: a float would trade this env's reproducibility for a tick rate it
            # does not have. Nothing here is racing a clock.
            bot = RemoteBot(spec, info, connect_timeout=self._connect_timeout)
            return AsyncBotControl(seat, bot, deadline=None)
        if isinstance(spec, str):
            return BotControl(seat, make_bot(spec, info))
        if isinstance(spec, type) or (callable(spec) and not hasattr(spec, "decide")):
            return BotControl(seat, spec(info))  # a factory: Callable[[SeatInfo], Bot]
        if hasattr(spec, "decide"):
            return BotControl(seat, spec)
        raise TypeError(
            f"opponent {spec!r} is none of: a bot name ({', '.join(BOT_NAMES)}), a callable taking "
            "a SeatInfo, an object with decide(obs) -> int, or a path to an agent's socket"
        )

    # --- seeding ------------------------------------------------------------------------------

    def _sow(self, seed: int | None) -> None:
        """Lay out the one seed tree a round hangs off.

        The shape is the scripts': ``SeedSequence(seed).spawn(1 + n_players)``, board first and
        then one stream per seat. Sharing it is what makes ``play.py --seed N --watch`` re-watchable
        as the very episode a seeded env plays first -- and, for a remote seat, what makes an agent
        process play the round a local bot in that seat would have played.
        """
        self._root = np.random.SeedSequence(seed)
        self._board_seq, *self._bot_seqs = self._root.spawn(1 + self.n_players)
        self._pending_seed = int(self._board_seq.generate_state(1)[0])

    def _take_board_seed(self) -> int:
        """The next episode's board seed: the opening first, then a fresh child per episode.

        Episodes must differ -- a training loop that replayed one food layout forever would teach
        very little -- while the whole sequence stays a function of the seed alone.
        """
        if self._pending_seed is not None:
            seed, self._pending_seed = self._pending_seed, None
            return seed
        return int(self._board_seq.spawn(1)[0].generate_state(1)[0])

    def _reseed_bots(self) -> None:
        """Rebuild every bot this env built itself, on the new tree's streams.

        Only the seats the env constructed -- a name or a factory. A policy handed in already built
        was never seeded here, and an agent in another process was seeded at its handshake and
        cannot be reached now; both still get their ``reset()`` from ``Game.reset`` a moment later,
        which for a shipped bot is what replays its stream when no new seed is given.
        """
        board = self.game.board
        for seat, control in enumerate(self.game.controls):
            spec = self._spec_for(seat)
            info = self._seat_info(board, seat)
            if isinstance(spec, str) and spec in BOT_REGISTRY:
                control.bot = _replace(control.bot, make_bot(spec, info))
            elif isinstance(spec, type) or (callable(spec) and not hasattr(spec, "decide")):
                # A factory may hand back something holding a socket -- partial(RemoteBot, path)
                # is the obvious one -- and the bot it replaces has to be released, or the agent
                # at the other end waits for a question that will never come.
                control.bot = _replace(control.bot, spec(info))

    def _spec_for(self, seat: int):
        if seat == self.agent_seat:
            return None
        return self._specs[seat - 1 if seat > self.agent_seat else seat]

    # --- the Gymnasium surface ----------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options=None) -> tuple[np.ndarray, dict]:
        """Start an episode.

        With a ``seed``, everything this env owns goes back to that seed's tree: the board, and
        every bot the env built. The same seed therefore replays not just one episode but the
        whole *sequence* of them, which is the property a training run needs to be comparable.
        Without one, the next episode takes the next board layout and the bots replay their own
        streams -- reproducible, and still different from the last episode.
        """
        super().reset(seed=seed)
        if seed is not None:
            self._sow(seed)
            self._reseed_bots()  # before Game.reset: it primes, and a primed bot must be the new one
        self.game.reset(self._take_board_seed())
        self._done = False

        obs = self._observation()
        self._draw()
        return obs, {**self._info(), "events": ()}

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Latch the action, play one tick, and report what the agent's seat saw.

        ``terminated`` is the controlled player dying -- the round may well go on without it, and
        in tournament mode it does. ``truncated`` is the tick budget running out with the agent
        still alive, which is the only other way an episode ends: the board itself stops only
        when nobody is left.
        """
        if self._done:
            raise RuntimeError(
                "this episode is over (or has not been started); call reset() before step(). "
                "The round itself may well continue -- the opponents outlive the agent -- but "
                "a dead seat's latch is never read, so stepping on would look like play and be "
                "nothing of the kind"
            )

        self.game.controls[self.agent_seat].set_action(self._validated(action))
        result = self.game.tick()

        # The agent dying is the whole of termination: the all-dead board implies it, so there
        # is no second branch to write. (The deferred N-ary env is where that stops being true.)
        terminated = not bool(result.alive[self.agent_seat])
        truncated = bool(not terminated and self.game.is_over())
        self._done = terminated or truncated

        # The reward is the game's score for this tick, exactly what the core paid the seat; a
        # dying snake claims no cell, so a tick cannot both feed and kill it. Shaping is a
        # wrapper's job, and the events are reported so it never has to undo the score first.
        reward = float(result.rewards[self.agent_seat])

        obs = self._observation()
        self._draw()
        events = (ATE,) * bool(result.ate[self.agent_seat]) + (DIED,) * terminated
        return obs, reward, terminated, truncated, {**self._info(), "events": events}

    def render(self):
        self._draw()

    def close(self) -> None:
        """Release the window and any seat that owns a worker or a socket. Idempotent."""
        if self._window is not None:
            self._window.close()
            self._window = None
        game = getattr(self, "game", None)  # a constructor that raised may not have got this far
        if game is not None:
            _close_all(game.controls)

    def _validated(self, action) -> int:
        """Refuse what ``action_space`` does not hold -- including 4, which the relay would take."""
        try:
            value = int(action)
        except (TypeError, ValueError):
            value = None
        if value is None or not 0 <= value < N_DIRECTIONS:
            names = ", ".join(f"{i}={name}" for i, name in enumerate(DIRECTION_NAMES))
            raise ValueError(
                f"seat {self.agent_seat} was given action {action!r}; the env's actions are "
                f"{names}. There is no 'keep going' action here: name the heading you want"
            )
        return value

    # --- the small things step() and reset() share --------------------------------------------

    def _observation(self) -> np.ndarray:
        return self.game.observe(self.agent_seat)

    def _info(self) -> dict:
        """Only what the step already computed. Anything richer is on ``env.unwrapped.game``."""
        board = self.game.board
        # Tiny array: list operations beat numpy's per-call overhead here, and tolist() already
        # hands back plain floats, which check_env's type-checking comparison wants.
        scores = board.scores.tolist()
        opponent_scores = scores[: self.agent_seat] + scores[self.agent_seat + 1 :]
        # Sorted, so it carries no seat order: opponents are not told apart in the observation
        # either, and a per-seat array would smuggle seat-dependence back in.
        opponent_scores.sort(reverse=True)
        return {
            "tick": self.game.tick_count,
            "length": int(board.state.length[self.agent_seat]),
            "n_alive": board.n_alive,
            # The board's running totals; the agent's own as a plain float, for check_env.
            "score": scores[self.agent_seat],
            "opponent_scores": tuple(opponent_scores),
        }

    def _draw(self) -> None:
        if self.render_mode != "human":
            return
        if self._window is None:
            self._window = _open_window(self.game, self.agent_seat, self._cell)
        # Never poll(): the window latches direction keys straight into the seat it watches, and
        # that seat is the agent's own relay here -- a stray keypress would overwrite the policy's
        # action. pump() keeps the event queue drained without reading anything from it.
        self._window.pump()
        self._window.draw(self.game)


def _is_socket_path(spec) -> bool:
    """A socket path is any ``os.PathLike``, or a string that looks like a path.

    The string rule is deliberately blunt so that a *misspelt bot name* stays a misspelt bot name:
    ``"greddy"`` has to reach ``make_bot`` and produce its list of alternatives, not spend ten
    seconds trying to connect to a socket that was never going to exist.
    """
    if isinstance(spec, os.PathLike):
        return True
    return isinstance(spec, str) and ("/" in spec or os.sep in spec)


def _open_window(game, seat: int, cell: int):
    # Imported here, not at the top: env/ stays pygame-free until a window is asked for.
    from ..runner.pygame_ui import PygameWindow

    # steer=False: the agent's seat is the policy's, so the window claims no seat and lets
    # direction keys fall through. The env never polls anyway; this makes a poll harmless too.
    return PygameWindow(game, seat=seat, cell=cell, steer=False)


def _close_all(controls) -> None:
    """Release every seat that owns a worker or a socket, whichever end holds it.

    ``AsyncBotControl.close`` forwards to its bot; a plain ``BotControl`` has no ``close`` at all,
    so a bot with one -- a factory that returned a ``RemoteBot``, say -- is reached directly.
    """
    for control in controls:
        close = getattr(control, "close", None)
        if close is not None:
            close()
        else:
            _close(getattr(control, "bot", None))


def _close(bot) -> None:
    close = getattr(bot, "close", None)
    if close is not None:
        close()


def _replace(old, new):
    """Swap a bot for a freshly built one, releasing whatever the old one held."""
    if old is not new:
        _close(old)
    return new


__all__ = ["MAX_PLAYERS", "SnakeEnv"]
