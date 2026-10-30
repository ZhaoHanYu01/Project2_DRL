"""Multiplayer Snake for a deep reinforcement learning course."""

from .control import Game, PlayerControl, make_bot
from .core import Board

__all__ = ["Board", "Game", "PlayerControl", "make_bot"]
