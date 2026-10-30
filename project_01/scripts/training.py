import numpy as np


class TabularAgent:
    def key(self, observation: np.ndarray) -> int:
        """The observation as a unique integer, ready to be the key of a dict holding your action
        values.

        An observation is an ``int8`` array of the board's shape, as described in section
        "Observation Space" in the README, and NumPy arrays are not hashable.
        """
        return int.from_bytes(observation.tobytes(), "big")

    def forward(self, observation, deterministic: bool = False) -> int:
        """Return the action to take on `observation`.

        `deterministic=True` asks for the best action, without exploration. Training never passes
        it; only evaluation does.
        """
        raise NotImplementedError

    def update(self, *rollout) -> None:
        """Learn from one chunk of `gymnasium_rollout_generator`:

            observations: O_0, O_1,  ..., O_(T-1), O_T
            actions:      A_0, A_1,  ..., A_(T-1)
            rewards:           R_1,  ..., R_(T-1), R_T
            terminated:        Bool, ..., Bool,    Bool
            truncated:         Bool, ..., Bool,    Bool
            infos:             dict, ..., dict,    dict

        A chunk never spans two episodes; it is a whole one with ``rollout_steps=None``.
        """
        raise NotImplementedError


def gymnasium_rollout_generator(env, agent, rollout_steps=None, seed=None, deterministic=False):
    """Play without end, resetting at every episode's end. Yield the six entries of
    `TabularAgent.update` every `rollout_steps` steps or at the episode's end, whichever comes first
    (`None`: whole episodes). Only the first reset is seeded.

    `observations` is one array, shape ``(T+1, H, W)``; `infos` stays a list of dicts.
    """
    observation, _ = env.reset(seed=seed)
    observations = [observation]
    actions, rewards, terminations, truncations, infos = [], [], [], [], []

    while True:
        action = agent.forward(observation, deterministic=deterministic)
        observation, reward, terminated, truncated, info = env.step(action)
        observations.append(observation)
        actions.append(action)
        rewards.append(reward)
        terminations.append(terminated)
        truncations.append(truncated)
        infos.append(info)

        if terminated or truncated or len(actions) == rollout_steps:
            yield (np.array(observations), np.array(actions), np.array(rewards, dtype=float),
                   np.array(terminations), np.array(truncations), infos)  # fmt: skip
            if terminated or truncated:
                observation, _ = env.reset()
            observations = [observation]
            actions, rewards, terminations, truncations, infos = [], [], [], [], []


def train(env, agent, total_episodes=np.inf, total_steps=np.inf, rollout_steps=None, seed=0):
    """Train `agent` in place, one `update` per chunk of `gymnasium_rollout_generator`, until
    `total_episodes` episodes have ended or `total_steps` steps are played, whichever comes first.
    The last chunk is played to its end, so `total_steps` is overshot by less than one chunk. Each
    returned list holds one entry per chunk: one per episode only with `rollout_steps=None`.
    """
    assert min(total_episodes, total_steps) < np.inf, (
        "No budget: give `total_episodes` or `total_steps`."
    )
    observations, actions, rewards, terminations, truncations, infos = [], [], [], [], [], []
    episodes = steps = 0
    for rollout in gymnasium_rollout_generator(env, agent, rollout_steps, seed=seed):
        agent.update(*rollout)
        for chunks, chunk in zip(
            (observations, actions, rewards, terminations, truncations, infos), rollout
        ):
            chunks.append(chunk)
        steps += len(actions[-1])
        if terminations[-1][-1] or truncations[-1][-1]:  # the episode ended
            episodes += 1
        if episodes >= total_episodes or steps >= total_steps:
            break

    return observations, actions, rewards, terminations, truncations, infos
