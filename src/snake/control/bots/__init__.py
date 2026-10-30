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

Not every bot is published: the student repository leaves ``expert`` out (see "Publishing" in
DEVELOPING.md), so it is registered only when its module is there, and ``BOT_NAMES`` -- every help
text and error message -- names exactly the bots this checkout has.
"""

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..seat_info import SeatInfo
from .greedy import GreedyBot
from .random_bot import RandomBot
from .survival import SurvivalBot

try:
    from .expert import ExpertBot
except ModuleNotFoundError as exc:
    # Only the module itself may be missing: a missing dependency *inside* it is a real error.
    if exc.name != f"{__name__}.expert":
        raise
    ExpertBot = None


@runtime_checkable
class Bot(Protocol):
    """Given an observation, return an action.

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
    """

    def decide(self, obs: np.ndarray) -> int: ...


BOT_REGISTRY: dict[str, type] = {
    "random": RandomBot,
    "greedy": GreedyBot,
    "survival": SurvivalBot,
}
if ExpertBot is not None:
    BOT_REGISTRY["expert"] = ExpertBot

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


def resolve_bot(spec: str) -> Callable[[SeatInfo], Bot]:
    """The factory a command-line bot spec names: a shipped bot's name, or ``FILE.py[:NAME]``.

    A name returns its class (a class is a factory). ``FILE.py:NAME`` imports that file and returns
    its attribute ``NAME``, ``make_agent`` when the ``:NAME`` is left out -- the hand-in contract,
    so ``project_02/handin.py`` is a spec as it stands, and so is ``handin.py:MyAgent``. Either way
    the caller builds the seat with ``factory(info)``. This is how a student puts a bot of their own
    into ``scripts/play.py`` without editing anything under ``src/``.

    The file's own directory goes on ``sys.path`` first, so the file imports as it would when run
    from there: a ``helpers.py`` next to it resolves, and so does ``from scripts.training import
    Agent``, Project 02's own import. Without it that import is not a wrong module but no module at
    all -- ``sys.path[0]`` is the running script's directory, and ``scripts`` is a namespace package
    whose one portion is the file's ``scripts/``. The module is registered under the file's stem, so
    two files with the same stem in one process share one module: one hand-in per process, as the
    tournament runs them, is the supported case.

    Raises ``BotSpecError`` when the spec names nothing; whatever the file raises while it is
    imported propagates unchanged.

    ``SnakeEnv`` does not take this form -- in Python, pass the class itself, and a ``str`` with a
    ``/`` is a socket path there.
    """
    head, sep, tail = spec.rpartition(":")
    if sep and head.endswith(".py"):
        filename, attribute = head, tail
    elif spec.endswith(".py"):
        filename, attribute = spec, "make_agent"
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
        raise BotSpecError(f"{path}: {attribute} is not callable; it should take a SeatInfo")
    return factory


__all__ = [
    "BOT_NAMES",
    "BOT_REGISTRY",
    "Bot",
    "BotSpecError",
    "GreedyBot",
    "RandomBot",
    "SeatInfo",
    "SurvivalBot",
    "make_bot",
    "resolve_bot",
]
