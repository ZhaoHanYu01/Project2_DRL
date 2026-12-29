"""Hand-in for Project 02: your trained agent and the function that loads it.

The assignment sheet (2.1) says what to hand in and how we run it. What is easy to get wrong:

Keep the name and the signature of `load_agent`, and load your trained weights in it, not in the
first `forward`: a decision runs against the clock, `load_agent` does not. We may call it again
between rounds.

`forward` is not told where a round starts or ends. If it misses the time limit, your snake moves
forward in that tick, and your agent may not be shown every observation.

Load files by a path relative to this one, ``Path(__file__).with_name(...)``, and put everything
this file imports into your zip, the ``scripts/`` folder included.

To watch your hand-in play before you hand it in, run from the repository's root:

    uv run python scripts/play.py --config tournament-14x14 --watch project_02/handin.py
"""

import copy
import numpy as np
import torch

from scripts.architecture import make_cnn
from scripts.dqn import NaiveDeepQLearningAgent, ReplayBuffer
from scripts.features import one_hot
from scripts.agent import Agent

def make_q_network():
    """Create a fresh CNN that predicts one Q-value per action."""
    cnn = make_cnn(shape=(14, 14), n_outputs=3, channels=(16, 16), strides=(1, 1), in_channels=14)
    return cnn

def features(observations):
    return one_hot(observations).flatten(-4, -3)  # works with and without a batch dimension

class DQNAgent(NaiveDeepQLearningAgent):
    """DQN: deep Q-learning with a replay buffer and a target network."""

    def __init__(self, make_q_network, features, n_actions, gamma, alpha, seed=None, epsilon=0.1, device= None, buffer_size=10_000, batch_size=128, tau=0.005):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        super().__init__(make_q_network, features, n_actions, gamma, alpha, seed, epsilon, device=device)
        self.buffer = ReplayBuffer(buffer_size)
        self.batch_size = batch_size
        self.target_network = copy.deepcopy(self.q_network)  # θ⁻: a copy, with parameters of its own
        self.tau = tau

    def update(self, *rollout):
        states, actions, rewards, terminations, _, _ = rollout
        for t in range(len(actions)):  # t = 0 alone when called after every step
            self.buffer.push(states[t], actions[t], rewards[t], states[t + 1], terminations[t])
        if len(self.buffer) >= self.batch_size:
            states, actions, rewards, next_states, terminations = self.buffer.sample(self.batch_size, self.rng, device=self.device)
            with torch.no_grad(): 
                targets = rewards + (1 - terminations.float()) * self.gamma * self.target_network(self.features(next_states)).max(dim=1).values
            predictions = self.q_network(self.features(states)).gather(1, actions.unsqueeze(1)).squeeze(1)
            loss = ((targets - predictions) ** 2).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                for target_parameter, parameter in zip(self.target_network.parameters(), self.q_network.parameters()):
                    target_parameter.lerp_(parameter, self.tau)  # θ⁻ ← (1 - τ) θ⁻ + τ θ


def load_agent() -> Agent:
    """Your agent with its trained weights loaded."""
    raise NotImplementedError