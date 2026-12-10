"""A human-facing wrapper around the raw state arrays.

``Board`` owns the arrays and the RNG, and exists for rendering, debugging and readable
tests. The jitted step stays a free function; later layers (``control/``, ``runner/``,
``env/``) talk to ``Board`` and never touch the arrays directly.
"""

import numpy as np

from .constants import (
    ACTION_NONE,
    BODY_BASE,
    DEATH_REWARD,
    EMPTY,
    FOOD,
    FOOD_REWARD,
    N_ACTIONS,
    OBSTACLE,
)
from .state import GameState, create_state
from .step import get_step

_PLAYER_CHARS = "abcd"


class Board:
    """A multiplayer Snake board.

    Steady pace: every living snake advances one cell per tick. Eating food grows the tail
    by one, up to ``max_length`` if one is given. Biting the border, an obstacle, or any snake's body is fatal, and two heads
    meeting the same cell kill each other. Dead snakes stay on the board as obstacles.

    A snake scores ``food_reward`` per meal and ``death_reward`` when it dies -- the game's
    own scoring, ``+1``/``0`` unless a game says otherwise: by default the score is the food eaten.
    ``scores`` and ``food_eaten`` are the round's running totals per seat, and the only ones:
    everything above the board reads them rather than summing the step's outputs itself.
    """

    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        n_players: int = 4,
        initial_length: int = 3,
        food_spawn_prob: float = 0.05,
        max_food: int | None = None,
        initial_food: int | None = None,
        max_length: int | None = None,
        food_reward: float = FOOD_REWARD,
        death_reward: float = DEATH_REWARD,
        seed: int | None = None,
        use_numba: bool = True,
    ):
        self.width = width
        self.height = height
        self.n_players = n_players
        self.initial_length = initial_length
        self.food_spawn_prob = food_spawn_prob
        self.max_food = n_players if max_food is None else max_food
        self.initial_food = n_players if initial_food is None else initial_food
        if max_length is not None and not initial_length <= max_length:
            raise ValueError(
                f"max_length must be at least initial_length ({initial_length}) or None, "
                f"got {max_length!r}"
            )
        self.max_length = max_length
        # Floats always: an int would make numba compile (and cache) a second specialization.
        self.food_reward = float(food_reward)
        self.death_reward = float(death_reward)
        self.seed = seed
        self._step = get_step(use_numba)

        # Reused across ticks so a step allocates nothing.
        self.rewards = np.zeros(n_players, dtype=np.float64)
        self.died = np.zeros(n_players, dtype=np.uint8)
        self.ate = np.zeros(n_players, dtype=np.uint8)
        # The round's running totals per seat: ``rewards`` and ``ate`` summed since the last reset.
        self.scores = np.zeros(n_players, dtype=np.float64)
        self.food_eaten = np.zeros(n_players, dtype=np.int64)

        self.reset(seed)

    def reset(self, seed: int | None = None) -> GameState:
        """Start a fresh round. Passing a seed makes the whole episode reproducible."""
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.state = create_state(
            width=self.width,
            height=self.height,
            n_players=self.n_players,
            initial_length=self.initial_length,
            rng=self.rng,
            initial_food=self.initial_food,
        )
        self.tick_count = 0
        self.rewards[:] = 0.0
        self.died[:] = 0
        self.ate[:] = 0
        self.scores[:] = 0.0
        self.food_eaten[:] = 0
        return self.state

    def step(self, actions) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance one tick.

        ``actions`` is one action per player; entries for dead players are ignored. Returns
        ``(rewards, died, ate)`` -- views onto the reused buffers, so copy them if you need
        to keep them past the next call.
        """
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.n_players,):
            raise ValueError(f"expected {self.n_players} actions, got shape {actions.shape}")
        # Validated through a Python list rather than np.any: on an array this small the
        # numpy reductions cost ~9us, several times more than the step they are guarding.
        action_list = actions.tolist()
        if min(action_list) < 0 or max(action_list) >= N_ACTIONS:
            raise ValueError(f"actions must be in 0..{N_ACTIONS - 1}, got {action_list}")

        s = self.state
        # Drawn unconditionally so the RNG stream never depends on the board contents.
        # One call for both draws; the values are identical to two successive scalar draws.
        rand_spawn, rand_cell = self.rng.random(2)

        s.n_food = int(
            self._step(
                s.grid,
                s.bodies,
                s.head_ptr,
                s.length,
                s.alive,
                s.direction,
                actions,
                self.food_spawn_prob,
                self.max_food,
                0 if self.max_length is None else self.max_length,  # 0 is "no cap" in the step
                self.food_reward,
                self.death_reward,
                s.n_food,
                rand_spawn,
                rand_cell,
                self.rewards,
                self.died,
                self.ate,
            )
        )
        self.scores += self.rewards
        self.food_eaten += self.ate
        self.tick_count += 1
        return self.rewards, self.died, self.ate

    # --- queries ---------------------------------------------------------------------

    @property
    def alive(self) -> np.ndarray:
        return self.state.alive

    @property
    def n_alive(self) -> int:
        # sum(tolist()) rather than .sum(): ~9x cheaper on an array this small, and this is
        # called every tick by the runners and envs built on top of Board.
        return sum(self.state.alive.tolist())

    @property
    def lengths(self) -> np.ndarray:
        return self.state.length

    def is_round_over(self) -> bool:
        """True once no snake is left. Single-agent termination is the env's business."""
        return self.n_alive == 0

    # --- rendering -------------------------------------------------------------------

    def render(self) -> str:
        """ASCII view: uppercase is a head, lowercase a body, ``*`` food, ``X`` a corpse."""
        heads = {
            self.state.head_cell(p): p for p in range(self.n_players) if self.state.alive[p] == 1
        }
        rows = ["+" + "-" * self.width + "+"]
        for y in range(self.height):
            row = ["|"]
            for x in range(self.width):
                cell = y * self.width + x
                v = int(self.state.grid[y, x])
                if v == EMPTY:
                    row.append(".")
                elif v == FOOD:
                    row.append("*")
                elif v == OBSTACLE:
                    row.append("X")
                else:
                    p = v - BODY_BASE
                    ch = _PLAYER_CHARS[p % len(_PLAYER_CHARS)]
                    row.append(ch.upper() if heads.get(cell) == p else ch)
            row.append("|")
            rows.append("".join(row))
        rows.append("+" + "-" * self.width + "+")
        # The score, not the length: on a capped game the length never moves.
        status = " ".join(
            f"{_PLAYER_CHARS[p]}={self.scores[p]:g}" + (" dead" if self.state.alive[p] == 0 else "")
            for p in range(self.n_players)
        )
        rows.append(f"tick={self.tick_count} food={self.state.n_food} {status}")
        return "\n".join(rows)

    def __str__(self) -> str:
        return self.render()


__all__ = ["ACTION_NONE", "Board"]
