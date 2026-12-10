"""The shipped opponents.

A bot is anything with ``decide(obs) -> int``. They stay plain Python -- they are not the
bottleneck, and students need to be able to read them. Selection is by name because that is how
the env constructor will configure opponents.

Every bot is built from a ``SeatInfo`` -- the same record an agent in another process is handed at
the handshake -- and derives its own ``numpy.random.Generator`` from the seed in it. Bot randomness
must never come from ``Board``'s generator: the board draws its two uniforms per tick
unconditionally so that the RNG stream cannot depend on board contents, and drawing bot decisions
from it would make the food layout depend on which opponents were configured -- so swapping an
opponent would change the food and destroy any A/B comparison between agents.
"""

import importlib.util
import inspect
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..seat_info import SeatInfo
from .advanced import AdvancedBot
from .agent_bot import AgentBot
from .greedy import GreedyBot
from .random_bot import RandomBot
from .survival import SurvivalBot


@runtime_checkable
class Bot(Protocol):
    """Given an observation, return an action: ``0`` forward, ``1`` left or ``2`` right, relative
    to the way the seat's snake is heading. An observation is the last two grids,
    ``(2, height, width)``: ``obs[-1]`` is the board as it stands, ``obs[0]`` the board a tick ago.

    One method is all that is required, and that is deliberate: a student's ten-line class is a bot
    without importing anything from us, and nothing here uses ``isinstance``.

    Two conventions on top, documented rather than enforced, because ``make_bot`` and the agent
    server are where they are actually checked:

    * **construction takes a ``SeatInfo``** -- ``def __init__(self, info)`` -- which is what makes
      one class usable as a local opponent, as an env opponent and as a remote agent unchanged;
    * **``reset()`` is optional and duck-typed**: the controls call it when a new round starts if it
      exists. Every shipped bot defines it as ``self.rng = np.random.default_rng(self.info.seed)``,
      the same line as its constructor, which is what makes the same seed replay the same *sequence*
      of rounds -- the property the env's ``reset(seed=...)`` promises. A bot without one simply
      carries its state into the next round.

    A trained agent has ``forward(obs, deterministic)`` instead and becomes a bot through
    ``AgentBot``. The two names differ on purpose: an agent seated as it is would have to be asked
    without ``deterministic=True``, and would play exploring.
    """

    def decide(self, obs: np.ndarray) -> int: ...


BOT_REGISTRY: dict[str, type] = {
    "random": RandomBot,
    "greedy": GreedyBot,
    "survival": SurvivalBot,
    "advanced": AdvancedBot,
}

BOT_NAMES = tuple(BOT_REGISTRY)


def make_bot(name: str, info: SeatInfo) -> Bot:
    """Build a shipped bot by name, from the record its seat was given.

    Character for character what ``scripts/agent.py``'s ``make_agent`` does in the agent's own
    process, which is what makes "this agent plays the round the local bot would" a claim about the
    transport rather than about seeding.
    """
    try:
        bot_class = BOT_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown bot {name!r}; available bots are {', '.join(BOT_NAMES)}"
        ) from None
    return bot_class(info)


class BotSpecError(ValueError):
    """A bot spec that names nothing: an unknown name, a missing file, a missing attribute.

    Its own class so a caller can report it in one line and still let everything the named file
    raises while it is imported -- the student's own code -- reach them with its traceback.
    """


def as_bot(player) -> Bot:
    """``player`` as a bot: itself if it has ``decide``, in an ``AgentBot`` if it is an agent.

    ``decide`` settles it where an object has both methods.
    """
    if hasattr(player, "decide"):
        return player
    if callable(getattr(player, "forward", None)):
        return AgentBot(player)
    raise TypeError(
        f"{player!r} is neither a bot nor an agent: it has no decide(obs) method and no "
        "forward(observation, deterministic) method"
    )


def build_bot(factory: Callable, info: SeatInfo) -> Bot:
    """The bot ``factory`` builds for the seat ``info`` describes.

    A factory takes the seat's ``SeatInfo`` or nothing, and returns a bot or an agent: a shipped
    bot's class and a ``make_agent(info)`` are factories, and so are a hand-in's ``load_agent``
    and an agent's class. Which of the two calls it gets is read from its signature
    (``takes_seat_info``).
    """
    return as_bot(factory(info) if takes_seat_info(factory) else factory())


def takes_seat_info(factory: Callable) -> bool:
    """Whether ``factory`` is called with the seat's ``SeatInfo``: wherever one of its parameters
    has no default. One that takes nothing cannot be seeded, so building it again changes
    nothing: that is what ``SnakeEnv`` reads here before a seeded reset."""
    try:
        parameters = inspect.signature(factory).parameters.values()
    except (TypeError, ValueError):  # no signature to read, as for some built-ins
        return True
    return any(
        parameter.kind is parameter.VAR_POSITIONAL
        or (
            parameter.default is parameter.empty
            and parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        )
        for parameter in parameters
    )


def resolve_bot(spec: str) -> Callable[[SeatInfo], Bot]:
    """The factory a command-line bot spec names: a shipped bot's name, or ``FILE.py[:NAME]``.

    A name returns its class (a class is a factory). ``FILE.py:NAME`` imports that file and takes
    its attribute ``NAME``, ``load_agent`` when the ``:NAME`` is left out -- the hand-in contract,
    so ``project_02/handin.py`` is a spec as it stands, and so is ``my_bots.py:MyBot``. ``NAME``
    is a factory as ``build_bot`` reads one: it takes the seat's ``SeatInfo`` or nothing and
    returns a bot or an agent. Either way the caller builds the seat with ``factory(info)``, one
    call per seat, so a file named for two seats loads two agents. This is how a student puts an
    agent or a bot of their own into ``scripts/play.py`` without editing anything under ``src/``.

    The file's own directory goes on ``sys.path`` first, so the file imports as it would when run
    from there: a ``helpers.py`` next to it resolves, and so does ``from scripts.agent import
    Agent``, Project 02's own import. Without it that import is not a wrong module but no module at
    all -- ``sys.path[0]`` is the running script's directory, and ``scripts`` is a namespace package
    whose one portion is the file's ``scripts/``. The module is registered under the file's stem, so
    two files with the same stem in one process share one module: one hand-in per process, as the
    tournament runs them, is the supported case.

    Raises ``BotSpecError`` when the spec names nothing; whatever the file raises while it is
    imported propagates unchanged.

    ``SnakeEnv`` does not take this form -- in Python, pass the agent, the function or the class
    itself, and a ``str`` with a ``/`` is a socket path there.
    """
    head, sep, tail = spec.rpartition(":")
    if sep and head.endswith(".py"):
        filename, attribute = head, tail
    elif spec.endswith(".py"):
        filename, attribute = spec, "load_agent"
    else:
        try:
            return BOT_REGISTRY[spec]
        except KeyError:
            raise BotSpecError(
                f"unknown bot {spec!r}; available bots are {', '.join(BOT_NAMES)}, "
                "or a file as FILE.py[:NAME]"
            ) from None

    path = Path(filename).resolve()
    if not path.is_file():
        raise BotSpecError(f"no such file: {path}")
    sys.path.insert(0, str(path.parent))
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[path.stem] = module
    module_spec.loader.exec_module(module)
    factory = getattr(module, attribute, None)
    if factory is None:
        raise BotSpecError(f"{path} defines no {attribute}")
    if not callable(factory):
        raise BotSpecError(
            f"{path}: {attribute} is not callable; it should take the seat's SeatInfo or nothing"
        )
    return partial(build_bot, factory)


__all__ = [
    "BOT_NAMES",
    "BOT_REGISTRY",
    "AdvancedBot",
    "AgentBot",
    "Bot",
    "BotSpecError",
    "GreedyBot",
    "RandomBot",
    "SeatInfo",
    "SurvivalBot",
    "as_bot",
    "build_bot",
    "make_bot",
    "resolve_bot",
    "takes_seat_info",
]
