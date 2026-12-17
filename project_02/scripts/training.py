"""The training loop provided for Project 02 (`gymnasium_rollout_generator`, `train`): Project
01's, but for `train`'s default seed, which is `None`. It trains an `Agent` of
``scripts/agent.py`` that also has an `update`."""

import numpy as np


def gymnasium_rollout_generator(env, agent, rollout_steps=None, seed=None, deterministic=False):
    """Play without end, resetting at every episode's end. Yield a rollout every `rollout_steps`
    steps or at the episode's end, whichever comes first (`None`: whole episodes):

        observations: O_0, O_1,  ..., O_(T-1), O_T
        actions:      A_0, A_1,  ..., A_(T-1)
        rewards:           R_1,  ..., R_(T-1), R_T
        terminated:        Bool, ..., Bool,    Bool
        truncated:         Bool, ..., Bool,    Bool
        infos:             dict, ..., dict,    dict

    A rollout never spans two episodes. One that ends before its episode does hands its last
    observation on: O_T is the next rollout's O_0. `observations` is one array: on this project's
    game, where an observation is the last two grids, of shape ``(T+1, 2, H, W)``. `infos` stays
    a list of dicts. Only the first reset is seeded.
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


def train(env, agent, total_episodes=np.inf, total_steps=np.inf, rollout_steps=None, seed=None):
    """Train `agent` in place, one `agent.update(*rollout)` per rollout of
    `gymnasium_rollout_generator`, until `total_episodes` episodes have ended or `total_steps`
    steps are played, whichever comes first. The last rollout is played to its end, so `total_steps`
    is overshot by less than one rollout. Each returned list holds one entry per rollout: one per
    episode only with `rollout_steps=None`.

    Everything returned stays in memory: roughly 2.3 GB per million steps with ``rollout_steps=1``,
    less with longer rollouts. For a long run, call `train` in stretches and keep only what you
    compute from each. A call that stops in the middle of an episode leaves it unfinished, since
    the next call starts with a reset; a stretch given as `total_episodes` ends with an episode.

    `seed` seeds the first reset of the call and nothing after it. With `None`, the default, that
    reset has no seed and the environment plays on with new episodes. Give every call a seed of
    its own or none: with the same seed in every call, every stretch replays the same episodes.
    An evaluation that resets `env` with a seed reseeds it too, so the stretch after it needs a
    new seed.
    """
    assert min(total_episodes, total_steps) < np.inf, (
        "No budget: give `total_episodes` or `total_steps`."
    )
    observations, actions, rewards, terminations, truncations, infos = [], [], [], [], [], []
    episodes = steps = 0
    for rollout in gymnasium_rollout_generator(env, agent, rollout_steps, seed=seed):
        agent.update(*rollout)
        for parts, part in zip(
            (observations, actions, rewards, terminations, truncations, infos), rollout
        ):
            parts.append(part)
        steps += len(actions[-1])
        if terminations[-1][-1] or truncations[-1][-1]:  # the episode ended
            episodes += 1
        if episodes >= total_episodes or steps >= total_steps:
            break

    return observations, actions, rewards, terminations, truncations, infos
