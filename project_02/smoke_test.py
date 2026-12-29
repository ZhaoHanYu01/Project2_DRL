"""One local Snake DQN check. Place beside handin.py and run: uv run python smoke_test.py

Alternatively, copy the block starting at "def smoke_test()" to the bottom
of handin.py, where DQNAgent, features, make_q_network and torch already exist.
No checkpoint is saved and no existing agent is modified.
"""
import torch

from handin import DQNAgent, features, make_q_network


def smoke_test():
    """Check action selection, replay and the first gradient step on CPU."""
    import gymnasium as gym
    import snake.env  # registers the Snake environments
    from scripts.training import train

    torch.manual_seed(0)
    torch.set_num_threads(1)
    env = gym.make("snake/tournament-14x14")
    try:
        agent = DQNAgent(
            make_q_network=make_q_network,
            features=features,
            n_actions=env.action_space.n,
            gamma=0.99,
            alpha=0.001,
            seed=0,
            batch_size=128,
        )
        print("Device:", agent.device)

        # One board pair -> 14 channels -> one Q-value per action.
        observation, _ = env.reset(seed=0)
        state = torch.as_tensor(observation, device=agent.device)
        planes = agent.features(state)
        with torch.no_grad():
            q = agent.q_network(planes[None])
        print("Observation:", observation.shape, "Features:", tuple(planes.shape))
        print("Q-values:", q[0].tolist())
        assert tuple(planes.shape) == (14, 14, 14), "Check features() for a single observation."
        assert q.shape == (1, 3) and torch.isfinite(q).all(), "Expected three finite Q-values."

        action = agent.forward(observation, deterministic=True)
        assert env.action_space.contains(action), f"Invalid action: {action}"
        assert action == q[0].argmax().item(), "The deterministic action is not greedy."
        print("Greedy action:", action)

        # A fresh agent with batch_size=128 should perform its first update on step 128.
        assert len(agent.buffer) == 0
        before = [p.detach().clone() for p in agent.q_network.parameters()]
        train(env, agent, total_steps=128, rollout_steps=1, seed=0)
        print("Replay buffer:", len(agent.buffer))
        assert len(agent.buffer) == 128, "Expected 128 stored transitions."
        assert all(torch.isfinite(p).all() for p in agent.q_network.parameters()), "Non-finite weights."
        assert any(not torch.equal(old, new) for old, new in zip(
            before, agent.q_network.parameters(), strict=True
        )), "The Q-network weights did not change."
        print("PASS: valid greedy action and Q-network weights changed after 128 steps.")
    finally:
        env.close()


if __name__ == "__main__":
    smoke_test()