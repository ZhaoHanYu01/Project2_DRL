"""Cell codes, direction/action encoding and movement deltas.

Everything here is a plain module-level constant rather than an ``Enum``: these names are
referenced from inside the jitted step, where numba freezes module globals as compile-time
constants but cannot handle enum members or class attributes.
"""

import numpy as np

# --- cell codes (the values stored in GameState.grid) ---------------------------------
OBSTACLE = -1  # corpse of a dead snake; permanent and lethal
EMPTY = 0
FOOD = 1
BODY_BASE = 2  # a living body cell of player p is stored as BODY_BASE + p

# --- directions -----------------------------------------------------------------------
# Clockwise, so that the reverse of d is (d + 2) % 4.
UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3
N_DIRECTIONS = 4

# --- actions --------------------------------------------------------------------------
# 0..3 request the corresponding absolute direction. ACTION_NONE expresses no preference
# and keeps the current heading -- the pace is steady, so it still advances one cell.
# NONE sits above the directions so that actions 0..3 are numerically identical to the
# directions they request, and `action < N_DIRECTIONS` tests "expresses a heading".
ACTION_NONE = 4
N_ACTIONS = 5

# Row/column deltas indexed by direction. y grows downward, matching array and screen order.
DY = np.array([-1, 0, 1, 0], dtype=np.int64)
DX = np.array([0, 1, 0, -1], dtype=np.int64)

# --- rewards --------------------------------------------------------------------------
# The game's score is the food eaten: dying ends a snake's round and scores nothing itself.
# A penalty for dying is a game's own choice (``death_reward``), or a wrapper's.
FOOD_REWARD = 1.0
DEATH_REWARD = 0.0

DIRECTION_NAMES = ("UP", "RIGHT", "DOWN", "LEFT")
ACTION_NAMES = ("UP", "RIGHT", "DOWN", "LEFT", "NONE")
