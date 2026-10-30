"""The env layer: the cadence a caller owns.

``SnakeEnv`` is one ``ExternalControl`` and N opponents -- the assembly ``scripts/play.py``
builds, with the caller's ``env.step`` in place of the window and the clock. Nothing below ``env/`` changes for it, which
is the claim the layering has been making since ``core/``.

``SnakeEnv`` pays the game's own score as its reward -- ``food_reward`` per meal and
``death_reward`` on dying, parameters of the game -- and reports ``info["events"]`` and
``info["score"]`` beside it, so reward shaping is a wrapper the student writes and never touches
what is scored. Importing this package registers the named configurations of ``registry.py`` with
gymnasium: ``gym.make("snake/solo-4x4")``.

``pygame`` is not imported here even for ``render_mode="human"`` -- the window is opened lazily
through ``runner/pygame_ui.py``, so a headless training run never imports it.
"""

from .events import ATE, DIED, EVENTS
from .registry import ENV_IDS, ENV_REGISTRY
from .snake_env import MAX_PLAYERS, SnakeEnv

__all__ = [
    "ATE",
    "DIED",
    "ENV_IDS",
    "ENV_REGISTRY",
    "EVENTS",
    "MAX_PLAYERS",
    "SnakeEnv",
]
