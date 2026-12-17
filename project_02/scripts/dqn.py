"""The given code of ``02-dqn-notebook.ipynb`` for Project 02: its replay buffer and its naive
deep Q-learning agent, each with a `device` to train on a GPU."""

import numpy as np
import torch
from scripts.agent import Agent


class ReplayBuffer:
    """The last `capacity` transitions, in arrays that are filled in a circle."""

    def __init__(self, capacity):
        # made with the first transition, which shows what a state looks like
        self.states = self.next_states = None
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminations = np.zeros(capacity, dtype=bool)
        self.capacity = capacity
        self.size = 0  # how many transitions are stored
        self.next = 0  # the index the next transition goes to

    def push(self, state, action, reward, next_state, terminated):
        """Store one transition; once the buffer is full, over the oldest one."""
        if self.states is None:  # a state keeps its shape and type: a grid stays ``int8``
            state = np.asarray(state)
            self.states = np.zeros((self.capacity, *state.shape), dtype=state.dtype)
            self.next_states = np.zeros((self.capacity, *state.shape), dtype=state.dtype)
        i = self.next
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.terminations[i] = next_state, terminated
        self.next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng, device=None):
        """`batch_size` of the stored transitions, drawn uniformly at random, as five tensors
        on `device`."""
        i = rng.integers(self.size, size=batch_size)  # with replacement
        arrays = (self.states, self.actions, self.rewards, self.next_states, self.terminations)
        return tuple(torch.as_tensor(array[i], device=device) for array in arrays)

    def __len__(self):
        return self.size


class NaiveDeepQLearningAgent(Agent):
    """Q-learning with a network in place of the table: one gradient step per transition.

    `make_q_network` returns a fresh network, from the features of a batch of states to one
    value per action. `features` makes those features of a tensor of states, on its device.
    """

    def __init__(
        self,
        make_q_network,
        features,
        n_actions,
        gamma,
        alpha,
        seed=None,
        epsilon=0.1,
        device="cpu",
    ):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
        self.gamma = gamma
        self.epsilon = epsilon
        self.device = torch.device(device)
        self.features = features  # a state -> its features
        # the estimates: the features of a state -> one value per action
        self.q_network = make_q_network().to(self.device)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=alpha)

    def forward(self, state, deterministic: bool = False) -> int:
        if not deterministic and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        state = torch.as_tensor(state, device=self.device)
        with torch.no_grad():
            # [None] makes the state a batch of one: not every network takes a single state.
            return int(self.q_network(self.features(state)[None]).argmax())

    def update(self, *rollout):
        """The Q-learning update, for a rollout of one step."""
        states, actions, rewards, terminations, _, _ = rollout
        state = torch.as_tensor(states[0], device=self.device)
        next_state = torch.as_tensor(states[1], device=self.device)
        with torch.no_grad():  # the target is a constant: no gradient flows through it
            # No bootstrap from a terminal state. A truncated step bootstraps like any other.
            next_value = self.q_network(self.features(next_state)[None]).max()
            target = rewards[0] + (0 if terminations[0] else self.gamma * next_value)
        loss = (target - self.q_network(self.features(state)[None])[0, actions[0]]) ** 2
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
