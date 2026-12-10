"""The control layer: who decides, and the loop that asks them.

``Game`` owns the tick. ``PlayerControl`` and its kinds make every player look the same to it, so
that nothing here -- or in ``core`` below -- knows whether a seat is an RL agent, a shipped bot or
a human. The observation builder is shared by all of them, so a bot cannot see more of the board
than a student's agent does, and so are the three actions (``actions``): every seat answers
forward, left or right, relative to its snake's heading.
"""

from .actions import FORWARD, N_SEAT_ACTIONS, SEAT_ACTION_NAMES, TURN_LEFT, TURN_RIGHT
from .async_control import AsyncBotControl
from .bots import (
    BOT_NAMES,
    BOT_REGISTRY,
    AgentBot,
    Bot,
    GreedyBot,
    RandomBot,
    SurvivalBot,
    as_bot,
    build_bot,
    make_bot,
    resolve_bot,
)
from .control import BotControl, ExternalControl, HumanControl, PlayerControl, RelayControl
from .game import Game, TickResult
from .observation import (
    N_FRAMES,
    N_OBS_CODES,
    OBS_CODE_NAMES,
    OBS_EMPTY,
    OBS_FOOD,
    OBS_OBSTACLE,
    OBS_OPP_BODY,
    OBS_OPP_HEAD,
    OBS_SELF_BODY,
    OBS_SELF_HEAD,
    PASSABLE,
    ObservationBuilder,
    build_observation,
)
from .seat_info import SeatInfo

__all__ = [
    "BOT_NAMES",
    "BOT_REGISTRY",
    "FORWARD",
    "N_FRAMES",
    "N_OBS_CODES",
    "N_SEAT_ACTIONS",
    "OBS_CODE_NAMES",
    "OBS_EMPTY",
    "OBS_FOOD",
    "OBS_OBSTACLE",
    "OBS_OPP_BODY",
    "OBS_OPP_HEAD",
    "OBS_SELF_BODY",
    "OBS_SELF_HEAD",
    "PASSABLE",
    "SEAT_ACTION_NAMES",
    "TURN_LEFT",
    "TURN_RIGHT",
    "AgentBot",
    "AsyncBotControl",
    "Bot",
    "BotControl",
    "ExternalControl",
    "Game",
    "GreedyBot",
    "HumanControl",
    "ObservationBuilder",
    "PlayerControl",
    "RandomBot",
    "RelayControl",
    "SeatInfo",
    "SurvivalBot",
    "TickResult",
    "as_bot",
    "build_bot",
    "build_observation",
    "make_bot",
    "resolve_bot",
]
