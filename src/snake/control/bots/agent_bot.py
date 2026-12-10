"""A trained agent in a seat.

An agent answers ``forward(observation, deterministic=False)``; a seat asks ``decide(obs)``. Both
take the same observation, the last two grids, and return the same three actions, relative to
the snake's heading, so the one thing between them is how the agent is asked: for its best
action, without exploration.
"""

import numpy as np


class AgentBot:
    """The bot that plays ``agent``: ``decide(obs)`` is ``agent.forward(obs, deterministic=True)``.

    ``SnakeEnv`` and ``scripts/play.py`` wrap an agent in this themselves, so it is rarely written
    out. It has no ``reset()``: an agent is not told where a round starts, in a seat as little as
    in training. An agent that remembers its own snake plays one snake, so give every seat an
    agent of its own.
    """

    def __init__(self, agent):
        if not callable(getattr(agent, "forward", None)):
            raise TypeError(
                f"{agent!r} is no agent: it has no forward(observation, deterministic) method"
            )
        self.agent = agent

    def decide(self, obs: np.ndarray) -> int:
        return self.agent.forward(obs, deterministic=True)

    def __repr__(self) -> str:
        return f"AgentBot({self.agent!r})"
