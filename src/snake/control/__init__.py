"""The control layer: who decides, and the loop that asks them.

``Game`` owns the tick. ``PlayerControl`` and its kinds make every player look the same to it, so
that nothing here -- or in ``core`` below -- knows whether a seat is an RL agent, a shipped bot or
a human. The observation builder is shared by all of them, so a bot cannot see more of the board
than a student's agent does.
"""

from .async_control import AsyncBotControl
from .bots import (
    BOT_NAMES,
    BOT_REGISTRY,
    Bot,
    GreedyBot,
    RandomBot,
    SurvivalBot,
    make_bot,
    resolve_bot,
)
from .control import BotControl, ExternalControl, HumanControl, PlayerControl, RelayControl
from .game import Game, TickResult
from .observation import (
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
    "N_OBS_CODES",
    "OBS_CODE_NAMES",
    "OBS_EMPTY",
    "OBS_FOOD",
    "OBS_OBSTACLE",
    "OBS_OPP_BODY",
    "OBS_OPP_HEAD",
    "OBS_SELF_BODY",
    "OBS_SELF_HEAD",
    "PASSABLE",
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
    "build_observation",
    "make_bot",
    "resolve_bot",
]
