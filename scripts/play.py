"""Play a round yourself against the shipped bots, or watch the bots play one, in a window.

Seat 0 is a ``HumanControl``, the rest are ``BotControl``s; the real-time runner supplies the clock.
With ``--watch`` seat 0 is a bot too, and the window only watches -- the same seed tree, so the
same ``--seed`` opens on the same board either way, and so does ``SnakeEnv(seed=...)``.

    uv sync --extra fast --extra deep
    uv run python scripts/play.py --seed 3 --tps 8
    uv run python scripts/play.py --seed 3 --watch greedy

An agent or a bot of your own plays by file, ``FILE.py[:NAME]``: the agent the file's
``load_agent()`` returns -- the hand-in contract, so a hand-in plays as it stands -- or whatever
its ``NAME`` builds, an agent or a bot, called with the seat's ``SeatInfo`` or with nothing:

    uv run python scripts/play.py --watch project_02/handin.py
    uv run python scripts/play.py --opponents my_bots.py:MyBot,greedy

``--remote`` seats an agent from another process, over a Unix socket. It is a developer feature
(see DEVELOPING.md): the student repository does not ship ``snake.remote``, so it is imported only
when ``--remote`` is given. Start the agent first:

    uv run python scripts/agent.py --socket /tmp/snake-a.sock --bot greedy
    uv run python scripts/play.py --opponents random --remote /tmp/snake-a.sock

``--config`` plays a named game from ``snake.env.ENV_REGISTRY``, the one an assignment sheet
refers to. Explicit flags override it, as keyword arguments override it in ``gym.make``:

    uv run python scripts/play.py --config solo-4x4 --tps 4
    uv run python scripts/play.py --config tournament-14x14
"""

import argparse
import itertools
import sys

import numpy as np

from snake.control import (
    BOT_NAMES,
    AsyncBotControl,
    BotControl,
    Game,
    HumanControl,
    SeatInfo,
    resolve_bot,
)
from snake.control.bots import BotSpecError
from snake.core import Board
from snake.env import ENV_REGISTRY
from snake.runner import RealtimeRunner

# What the game looks like when neither --config nor a flag says otherwise: the documented
# 20x20, four-seat game against three of the shipped bots, with no tick budget.
DEFAULTS = {
    "opponents": "greedy,survival,random",
    "width": 20,
    "height": 20,
    "max_ticks": None,
}
# The registry keys that reach ``Board`` unchanged. Anything a configuration holds beyond these
# and the four above is refused, so a new registry entry cannot be half-applied here in silence.
BOARD_KEYS = (
    "initial_length",
    "food_spawn_prob",
    "max_food",
    "initial_food",
    "max_length",
    "food_reward",
    "death_reward",
)


def resolve_config(args) -> tuple[dict, dict]:
    """Settle --config against the explicit flags: flags win, the configuration fills the rest.

    Returns the game-shaped settings (``opponents``, ``width``, ``height``, ``max_ticks``) and
    the keyword arguments to forward to ``Board``. The precedence is ``gym.make``'s, where a
    keyword argument overrides the registered configuration.
    """
    if args.config is None:
        config = {}
    else:
        try:
            config = dict(ENV_REGISTRY[args.config])
        except KeyError:
            sys.exit(
                f"unknown game configuration {args.config!r}; "
                f"available: {', '.join(ENV_REGISTRY)}\n"
            )
    unknown = sorted(set(config) - set(DEFAULTS) - set(BOARD_KEYS))
    if unknown:
        sys.exit(
            f"configuration {args.config!r} sets {', '.join(unknown)}, which play.py cannot apply\n"
        )

    settings = {}
    for key, fallback in DEFAULTS.items():
        given = getattr(args, "ticks" if key == "max_ticks" else key)
        if given is not None:
            settings[key] = given
        elif key in config:
            settings[key] = config[key]
        else:
            settings[key] = fallback
    if isinstance(settings["opponents"], str):
        names = settings["opponents"].split(",")
        settings["opponents"] = [name.strip() for name in names if name.strip()]
    else:
        settings["opponents"] = list(settings["opponents"])
    if settings["max_ticks"] == 0:
        settings["max_ticks"] = None  # --ticks 0 means unlimited
    return settings, {key: config[key] for key in BOARD_KEYS if key in config}


def main() -> None:
    # Raw: the docstring's example commands are one per line, and argparse would refill them
    # into a paragraph.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tps", type=float, default=4.0, help="ticks per second (default 4)")
    parser.add_argument(
        "--config",
        default=None,
        metavar="NAME",
        help="play a named game from snake.env.ENV_REGISTRY -- the game an assignment sheet "
        f"refers to. One of: {', '.join(ENV_REGISTRY)}. It supplies the board, its food rules, "
        "the opponents and the tick budget; --opponents, --width, --height and --ticks still "
        "override it.",
    )
    parser.add_argument(
        "--opponents",
        default=None,
        help="comma-separated bots for the other seats: "
        f"{', '.join(BOT_NAMES)}, or a file of your own as FILE.py[:NAME], as for --watch "
        f"(default: {DEFAULTS['opponents']})",
    )
    parser.add_argument("--width", type=int, default=None, help="default 20")
    parser.add_argument("--height", type=int, default=None, help="default 20")
    parser.add_argument(
        "--cell",
        type=int,
        default=None,
        help="pixels per board cell; default 26, scaled up so a small board still fills a window",
    )
    parser.add_argument(
        "--ticks", type=int, default=None, help="tick budget; 0 means unlimited (the default)"
    )
    parser.add_argument(
        "--numba",
        action="store_true",
        help="jit the step. Off by default: a round at 8 ticks/sec cannot notice the speedup, "
        "and a cold numba cache would stall the first frame for seconds.",
    )
    parser.add_argument(
        "--async-bots",
        action="store_true",
        help="let the opponents think in worker threads between ticks, taking whatever is ready "
        "at the tick. Costs reproducibility and buys a window that never stalls behind a slow "
        "bot; the shipped bots are far too quick for you to see a difference.",
    )
    parser.add_argument(
        "--remote",
        action="append",
        default=[],
        metavar="PATH",
        help="developer feature, not in the student repository: play a seat with an agent "
        "listening on this Unix socket; repeat for more. Remote seats come after the "
        "--opponents seats. Start each agent first: "
        "uv run python scripts/agent.py --socket PATH --bot greedy",
    )
    parser.add_argument(
        "--remote-deadline",
        default=None,
        metavar="SECONDS",
        help="with --remote: how long a tick waits for a remote answer before the snake goes "
        "forward. Default is half a tick period; 'none' blocks, which keeps the round reproducible but lets a slow "
        "agent stall the window.",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=10.0,
        help="with --remote: how long to wait for each remote agent to start listening",
    )
    parser.add_argument(
        "--survive",
        action="store_true",
        help="keep watching after you die, until no snake is left (the tournament rule)",
    )
    parser.add_argument(
        "--watch",
        nargs="?",
        const="greedy",
        default=None,
        metavar="BOT",
        help="watch instead of play: seat 0 is this bot (default greedy), and the round runs "
        f"until no snake is left. One of: {', '.join(BOT_NAMES)}, or a file of your own as "
        "FILE.py[:NAME]: the agent its load_agent() returns, or the agent or bot its NAME "
        "builds (called with the seat's SeatInfo, or with nothing).",
    )
    args = parser.parse_args()

    try:
        from snake.runner.pygame_ui import PygameWindow
    except ModuleNotFoundError as exc:
        sys.exit(f"{exc}\n")

    settings, board_kwargs = resolve_config(args)
    opponents = settings["opponents"]
    # Every spec resolved up front, so a typo or a file that does not import is one line on the
    # terminal before any window opens, not a traceback behind one.
    factories = {}
    for spec in opponents + ([] if args.watch is None else [args.watch]):
        try:
            factories[spec] = resolve_bot(spec)
        except BotSpecError as exc:
            sys.exit(f"{exc}\n")
    width, height, max_ticks = settings["width"], settings["height"], settings["max_ticks"]
    # A 4x4 board at 26 px is a 104 px window with a HUD that cannot fit its own text.
    cell = args.cell if args.cell is not None else max(26, 520 // max(width, height))
    n_players = 1 + len(opponents) + len(args.remote)
    if n_players > 4:
        you = "you" if args.watch is None else f"{args.watch} in seat 0"
        sys.exit(
            f"that is {n_players} players: {you}, {len(opponents)} local bot(s) and "
            f"{len(args.remote)} remote agent(s). The board seats at most 4 -- drop some "
            "--opponents to make room for the --remote seats.\n"
        )
    # deadline is the reproducibility trade, and it is made here, where the mode is known: a
    # person is in the loop, so the round is already unreproducible and a window that never
    # stalls is what is left to want. Half a period still leaves an agent the whole tick it
    # was given at start(), and then some.
    if args.remote_deadline is None:
        remote_deadline = 0.5 / args.tps
    elif str(args.remote_deadline).lower() == "none":
        remote_deadline = None
    else:
        remote_deadline = float(args.remote_deadline)

    # One seed, independent streams, exactly as SnakeEnv derives them -- so the same --seed
    # gives the same opening with and without --watch, and you can re-watch a layout bot-only.
    seeds = itertools.count(args.seed)
    board_seq, *bot_seqs = np.random.SeedSequence(args.seed).spawn(1 + n_players)
    board = Board(
        width=width,
        height=height,
        n_players=n_players,
        seed=int(board_seq.generate_state(1)[0]),
        use_numba=args.numba,
        **board_kwargs,
    )
    next(seeds)  # args.seed is the opening; restarts take the ones after it

    def info(p):
        # Every seat gets the same record, local or remote: bot_seqs[p] is the stream a local bot
        # in this seat would have been handed, and the budget is the clock this window runs on.
        return SeatInfo.for_board(board, seat=p, seed=bot_seqs[p], budget=1.0 / args.tps)

    def seat(p, spec):
        bot = factories[spec](info(p))
        # deadline=0.0: a person is in the loop, so reproducibility is already gone and
        # smoothness is what is left to want.
        return AsyncBotControl(p, bot, deadline=0.0) if args.async_bots else BotControl(p, bot)

    # Built inside the try: an async seat owns a worker thread from the moment Game primes it,
    # and a failure in the window or the runner's roster check must not leave one running. The
    # remotes are tracked separately as well, because a failure connecting the second one would
    # otherwise leak the first -- there is no control list holding it yet.
    controls = window = None
    remotes = []
    try:
        if args.remote:
            from snake.remote import RemoteBot  # local: the student repository has no remote/

        for i, path in enumerate(args.remote):
            p = 1 + len(opponents) + i
            # The same record a local bot in this seat would have been built from, so the agent
            # joins the project's one seed tree rather than inventing its own.
            remotes.append(RemoteBot(path, info(p), connect_timeout=args.connect_timeout))
            print(f"seat {p}: {path} — {remotes[-1].name}")

        # A remote seat is always asynchronous, whatever --async-bots says: that flag is about
        # the local bots, and a socket read in the tick would stall the clock for its whole
        # round-trip. This is the "waiting bot" row of the table in CLAUDE.md.
        # Watching swaps one seat's control and nothing else: the board, the seed tree and the
        # other seats are built exactly as for play, which is what makes an opening re-watchable.
        first = HumanControl(0) if args.watch is None else seat(0, args.watch)
        controls = (
            [first]
            + [seat(p, name) for p, name in enumerate(opponents, start=1)]
            + [AsyncBotControl(bot.seat, bot, deadline=remote_deadline) for bot in remotes]
        )
        game = Game(board, controls, max_ticks=max_ticks)
        window = PygameWindow(game, seat=0, cell=cell, steer=args.watch is None)

        game_name = f"game {args.config}  ·  " if args.config is not None else ""
        if args.watch is None:
            print(
                f"{game_name}seed {args.seed}  ·  you are the green snake  ·  "
                f"opponents: {', '.join(opponents) or 'none'}"
            )
            print("left/right arrow (or A/D) turns the snake  ·  r = restart  ·  q = quit")
            print("re-watch this opening bot-only: add --watch to this command")
        else:
            lineup = [args.watch] + opponents + [f"remote {path}" for path in args.remote]
            print(
                f"{game_name}seed {args.seed}  ·  watching: "
                + ", ".join(f"{'abcd'[p]}={name}" for p, name in enumerate(lineup))
            )
            print("r = restart  ·  q = quit")

        runner = RealtimeRunner(
            game,
            window,
            [window],
            tps=args.tps,
            # Watching has nobody to stop for, so it is the tournament rule, as --survive asks.
            stop_when_dead=() if args.survive or args.watch is not None else (0,),
            next_seed=lambda: next(seeds),
        )
        summary = runner.run()
    finally:
        if window is not None:
            window.close()
        for control in controls or ():
            close = getattr(control, "close", None)
            if close is not None:
                close()
        for bot in remotes:  # covers a partial connect; close() is idempotent
            bot.close()

    # Playing, the round is yours; watching, every seat is equally the point.
    shown = [0] if args.watch is None else range(n_players)
    print(f"\n{summary.reason}: {summary.ticks} ticks")
    for p in shown:
        who = "you" if args.watch is None else "abcd"[p]
        print(
            f"  {who}: length {int(summary.lengths[p])}, ate {int(summary.food_eaten[p])}, "
            f"score {summary.scores[p]:+g}" + ("" if summary.alive[p] else ", dead")
        )
    # Per lifetime, not per round: Game.reset clears the round counter, so a player who pressed
    # r before quitting would otherwise be told every round went fine.
    missed = [(c.index, c.total_misses) for c in controls if hasattr(c, "total_misses")]
    if missed and any(n for _, n in missed):
        detail = ", ".join(f"seat {p}: {n}" for p, n in missed)
        print(f"worker seats missed a deadline and went forward — {detail}")
    elif missed:
        print("every worker seat answered in time, in every round")


if __name__ == "__main__":
    main()
