"""The agent's interface for Project 02: what the competition asks of your agent."""


class Agent:
    def forward(self, observation, deterministic: bool = False) -> int:
        """Return the action to take on `observation`. `deterministic=True` asks for the best
        action, without exploration."""
        raise NotImplementedError
