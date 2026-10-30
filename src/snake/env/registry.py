"""Named game configurations, so an assignment can say "snake/solo-4x4" and mean one exact game.

A configuration is nothing but ``SnakeEnv`` keyword arguments, registered with gymnasium under
``snake/<name>``. ``gym.make`` builds that ``SnakeEnv`` and wraps it in nothing of ours; keyword
arguments given to it win over the configuration's, which is how a caller sets ``seed`` or
``render_mode`` -- and how an experiment varies one knob and keeps the rest. The scoring
(``food_reward``, ``death_reward``) is part of a configuration like its board: it is the game.
"""

from types import MappingProxyType

import gymnasium as gym

from .snake_env import SnakeEnv

ENV_REGISTRY = MappingProxyType(
    {
        # The tabular game: alone on 4x4, a snake fixed at length 2, exactly one food at any
        # time. The grid (head, neck, food) is then the whole state -- 672 of them.
        "solo-4x4": MappingProxyType(
            {
                "opponents": (),
                "width": 4,
                "height": 4,
                "initial_length": 2,
                "max_length": 2,
                # With max_food=1: the next food appears the tick this one is eaten.
                "food_spawn_prob": 1.0,
                "max_food": 1,
                "initial_food": 1,
                "max_ticks": 100,
                # Alone, the game's score is the food eaten: dying ends the episode and scores
                # nothing itself. The env pays this score, and the tournament ranks by it.
                "death_reward": 0.0,
            }
        ),
    }
)

ENV_IDS = tuple(f"snake/{name}" for name in ENV_REGISTRY)


def _make(**kwargs) -> SnakeEnv:
    return SnakeEnv(**kwargs)


for _id, _config in zip(ENV_IDS, ENV_REGISTRY.values(), strict=True):
    gym.register(id=_id, entry_point=_make, kwargs=dict(_config))
