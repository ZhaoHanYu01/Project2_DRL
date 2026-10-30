"""Hand-in for Project 01: your agent, your wrappers, and the function that builds both.

Keep the name and the signature of `setup`. Per training run we call it once, on a fresh
``gym.make("snake/solo-4x4")``, and train what it returns as in 1.3: 1M training steps, evaluated
with ``deterministic=True`` on the same env every 100k steps. So every hyperparameter is fixed
here, and reward shaping and custom observations are wrappers around `env`.

A wrapper lives for the whole run, so it may change over training -- count its own steps and anneal
a shaped reward, say. Note that it also sees the evaluation episodes; a schedule that needs the
exact training clock belongs in the agent, whose `update` sees training steps only. A wrapper may
change observations and rewards, and nothing else: anything more would manipulate the metric,
which reads the game's own score (``info["score"]``), whatever the reward.
"""

import gymnasium as gym
from scripts.training import TabularAgent


class MyAgent(TabularAgent):
    def forward(self, observation, deterministic: bool = False) -> int:
        raise NotImplementedError

    def update(self, *rollout) -> None:
        """`rollout` is `observations, actions, rewards, terminations, truncations, infos`; see
        `TabularAgent.update` for how they line up."""
        raise NotImplementedError


def setup(env: gym.Env) -> tuple[gym.Env, TabularAgent]:
    """`env` wrapped as in your run of 1.2, and a fresh, untrained agent with its hyperparameters."""
    return env, MyAgent()
