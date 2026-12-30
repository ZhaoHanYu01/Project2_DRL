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
import torch
from pathlib import Path
import numpy as np

from torch import nn

from scripts.architecture import make_cnn, MoveNet
from scripts.dqn import NaiveDeepQLearningAgent, ReplayBuffer
from scripts.features import one_hot
from scripts.agent import Agent
from scripts.move_features import encode 

def make_q_network(channels=32):
    """Create a CNN with configurable convolutional width."""
    return make_cnn(
        shape=(14, 14),
        n_outputs=3,
        channels=(channels, channels, 2 * channels),
        strides=(1, 1, 1),
        hidden=(128,),
        in_channels=14,
    )

def features(observations):
    return one_hot(observations).flatten(-4, -3)  # works with and without a batch dimension

# first attempt without feature engineering
class DQNAgent(NaiveDeepQLearningAgent):
    """DQN: deep Q-learning with a replay buffer and a target network."""

    def __init__(
        self, make_q_network, features, n_actions, gamma, alpha,
        seed=None, epsilon=1.0, device=None, buffer_size=100_000,
        batch_size=128, tau=0.005, epsilon_end=0.05,
        epsilon_decay_steps=100_000, learning_starts=5_000,
        train_freq=4
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        super().__init__(make_q_network, features, n_actions, gamma, alpha, seed, epsilon, device=device)
        if not 1 <= batch_size <= learning_starts <= buffer_size:
            raise ValueError(
                "Expected 1 <= batch_size <= learning_starts <= buffer_size"
            )

        self.buffer = ReplayBuffer(buffer_size)
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.target_network = copy.deepcopy(self.q_network)
        self.tau = tau
        self.max_grad_norm = 10.0
        if train_freq < 1:
            raise ValueError("train_freq must be positive")
        self.train_freq = train_freq

        # Linear epsilon decay
        if not 0 <= epsilon_end <= epsilon <= 1:
            raise ValueError("Expected 0 <= epsilon_end <= epsilon <= 1")

        if epsilon_decay_steps < 1:
            raise ValueError("epsilon_decay_steps must be positive")

        self.epsilon_start = epsilon
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.training_steps = 0

    def update(self, *rollout):
        states, actions, rewards, terminations, _, _ = rollout
        for t in range(len(actions)):  # t = 0 alone when called after every step
            self.buffer.push(states[t], actions[t], rewards[t], states[t + 1], terminations[t])

        # Linear epsilon decay based on environment steps
        self.training_steps += len(actions)
        progress = min(self.training_steps / self.epsilon_decay_steps, 1.0)
        self.epsilon = self.epsilon_end + (1 - progress) * (self.epsilon_start - self.epsilon_end)
        
        # Start learning only after collecting enough experience
        if (len(self.buffer) >= self.learning_starts and (self.training_steps - self.learning_starts) % self.train_freq == 0):
            states, actions, rewards, next_states, terminations = self.buffer.sample(self.batch_size, self.rng, device=self.device)
            with torch.no_grad(): 
                targets = rewards + (1 - terminations.float()) * self.gamma * self.target_network(self.features(next_states)).max(dim=1).values
            predictions = self.q_network(self.features(states)).gather(1, actions.unsqueeze(1)).squeeze(1)
            # Huber loss reduces the influence of large TD errors
            loss = nn.functional.huber_loss(
                predictions, targets, delta=1.0
            )

            self.optimizer.zero_grad()
            loss.backward()

            # Clip gradients to improve training stability
            grad_norm = nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=self.max_grad_norm)

            self.optimizer.step()
            with torch.no_grad():
                for target_parameter, parameter in zip(self.target_network.parameters(), self.q_network.parameters()):
                    target_parameter.lerp_(parameter, self.tau)  # θ⁻ ← (1 - τ) θ⁻ + τ θ
                            
                return torch.stack((
                    loss.detach(),
                    predictions.detach().mean(),
                    grad_norm.detach(),
                    (grad_norm > self.max_grad_norm).float(),
                ))
        else:
            return None  # Not enough experience to update yet

class FeatureAgent(DQNAgent):
    """DQN with a shared MLP and precomputed move features."""

    def __init__(self, *, gamma=0.99, alpha=0.001, **kwargs):

        super().__init__(
            make_q_network=MoveNet,
            features=nn.Identity(),
            n_actions=3,
            gamma=gamma,
            alpha=alpha,
            **kwargs,
        )

        # Cache the most recently encoded observation
        self._last_obs = None
        self._last_rows = None

    def _encode(self, obs):
        """Reuse the feature matrix for an unchanged observation."""

        if self._last_obs is None or not np.array_equal(obs, self._last_obs):
            self._last_rows = encode(obs)
            self._last_obs = obs.copy()

        return self._last_rows

    def forward(self, observation, deterministic=False):
        """Extract features before selecting an action."""

        rows = self._encode(observation)
        return super().forward(rows,deterministic=deterministic)

    def update(self, observations, *rest):
        """Store encoded features in the replay buffer."""

        rows = np.stack([self._encode(obs) for obs in observations])

        return super().update(rows, *rest)

class GreedyAgent(Agent):
    """The trained policy only: no optimizer, target network or replay buffer."""
    def __init__(self, q_network):
        self.q_network = q_network.eval()

    @torch.inference_mode()
    def forward(self, observation, deterministic: bool = False) -> int:
        # Even with the default argument, a competition agent never explores.
        q_values = self.q_network(features(observation)[None])
        return int(q_values[0].argmax().item())

class GreedyAgent(Agent):
    """Trained policy for competition without exploration."""

    def __init__(self, q_network):
        self.q_network = q_network.eval()

    @torch.inference_mode()
    def forward(self, observation, deterministic: bool = False) -> int:

        # Feature-engineered MLP
        if isinstance(self.q_network, MoveNet):
            x = torch.from_numpy(encode(observation))

        # Original CNN
        else:
            x = features(observation)

        # Add batch dimension and estimate Q-values
        q_values = self.q_network(x[None])

        return int(q_values[0].argmax().item())

def load_agent() -> Agent:

    path = Path(__file__).with_name("agent.pt")

    if not path.is_file():
        raise FileNotFoundError(
            f"Copy a trained best.pt to {path} before playing."
        )

    torch.set_num_threads(1)

    weights = torch.load(path,map_location="cpu",weights_only=True)

    # Identify the architecture from the first layer
    first = weights["0.weight"]

    if first.ndim == 2:
        network = MoveNet()

    else:
        network = make_q_network(channels=first.shape[0])

    network.load_state_dict(weights)
    return GreedyAgent(network)
