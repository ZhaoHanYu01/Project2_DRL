import argparse
import csv
from contextlib import closing
from datetime import datetime
from functools import partial
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import snake.env  # registers the Snake environments
import torch

from handin import DQNAgent, features, make_q_network
from scripts.checkpoint import save_weights
from scripts.training import gymnasium_rollout_generator


ENV_ID = "snake/tournament-14x14"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EVAL_SEED = 10_000


def evaluate_agent(agent, n_episodes=20, seed=EVAL_SEED):
    """Mean final game score on fixed boards, without exploration or learning."""
    if n_episodes < 1:
        raise ValueError("Evaluation needs at least one episode.")

    scores = []
    was_training = agent.q_network.training
    agent.q_network.eval()
    try:
        # Never reset the live training game when evaluating.
        with closing(gym.make(ENV_ID)) as env, torch.no_grad():
            for episode in range(n_episodes):
                observation, _ = env.reset(seed=seed + episode)
                while True:
                    action = agent.forward(observation, deterministic=True)
                    observation, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        # The score is a running total, not a per-step reward.
                        scores.append(info["score"])
                        break
    finally:
        agent.q_network.train(was_training)

    return float(np.mean(scores))


def train_single_run(env, agent, steps, interval, episodes, seed, directory):
    """Measure the untrained policy, then train continuously between evaluations."""
    history = []
    episode_scores = []
    best_score = -np.inf

    def record(step):
        nonlocal best_score
        # Only count training games that actually ended in this interval.
        training = float(np.mean(episode_scores)) if episode_scores else np.nan
        evaluation = evaluate_agent(agent, n_episodes=episodes)
        history.append((step, len(episode_scores), training, evaluation))
        # Step zero is a reference, never a trained checkpoint. Prefer later ties.
        if step >= agent.learning_starts and evaluation >= best_score:
            save_weights(agent.q_network, directory / "best.pt")
            best_score = evaluation
            print(f"  Saved best.pt at {step:,} steps (score {evaluation:.2f})", flush=True)
        train_text = f"{training:.2f}" if episode_scores else "  --"
        print(
            f"{step:>8,} steps"
            f" | training: {train_text} ({len(episode_scores)} games)"
            f" | evaluation: {evaluation:.2f}"
            f" | epsilon: {agent.epsilon:.4f}",
            flush=True,
        )
        episode_scores.clear()

    record(0)
    # One generator for the entire run: keep unfinished episodes across intervals.
    rollouts = gymnasium_rollout_generator(env, agent, rollout_steps=1, seed=seed)
    with closing(rollouts):
        for step in range(1, steps + 1):
            rollout = next(rollouts)
            agent.update(*rollout)
            _, _, _, terminated, truncated, infos = rollout
            if terminated[-1] or truncated[-1]:
                episode_scores.append(infos[-1]["score"])
            if step % interval == 0 or step == steps:
                record(step)

    return history

def save_results(history, directory):
    """Save mean scores over training steps, not episode indices or evaluation steps."""
    with (directory / "scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["steps", "training_episodes", "training_score", "evaluation_score"])
        for step, count, training, evaluation in history:
            writer.writerow([step, count, training if count else "", evaluation])

    steps, _, training, evaluation = np.asarray(history).T
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, training, "o-", label="Training (with exploration)")
    ax.plot(steps, evaluation, "o--", label="Evaluation (greedy)")
    ax.set(title="Snake DQN — tournament 14×14", xlabel="Training environment steps",
           ylabel="Mean final score per episode")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "learning_curves.png", dpi=200)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--interval", type=int, default=2_000, help="Steps between evaluations")
    parser.add_argument("--episodes", type=int, default=20, help="Games per evaluation")
    parser.add_argument("--seed", type=int, default=0, help="Training seed only")
    parser.add_argument("--channels", type=int, default=32, help="Filters in each convolution")
    parser.add_argument("--learning-starts", type=int, default=5_000, help="Number of transitions collected before learning starts")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.interval, args.episodes, args.channels) < 1:
        parser.error("steps, interval, episodes and channels must all be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be between 0 and 2**32 - 1.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Try --device cpu.")
    if args.steps < args.learning_starts:
        parser.error("--steps must be at least --learning-starts.")
    directory = RESULTS_DIR / datetime.now().strftime(
        f"cnn{args.channels}_seed{args.seed}_%Y%m%d_%H%M%S_%f"
    )
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {directory}", flush=True)

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # small CNN, one board per action
    with closing(gym.make(ENV_ID)) as env:
        # Same starting parameters as the 128-step smoke test.
        agent = DQNAgent(
            make_q_network=partial(make_q_network, channels=args.channels),
            features=features, n_actions=env.action_space.n,
            gamma=0.99, alpha=0.001, epsilon=1.0, epsilon_end=0.05,
            buffer_size=100_000, learning_starts=args.learning_starts,
            epsilon_decay_steps=100_000, batch_size=128,
            seed=args.seed, device=args.device,
        )
        print(f"Device: {agent.device} | {args.episodes} greedy games per evaluation")
        history = train_single_run(
            env, agent, args.steps, args.interval, args.episodes, args.seed, directory
        )

    # Keep every run separate; never replace the competition weights beside handin.py.
    save_weights(agent.q_network, directory / "final.pt")
    save_results(history, directory)
    before, after = history[0][-1], history[-1][-1]
    print(f"Mean evaluation score: {before:.2f} -> {after:.2f} (change {after - before:+.2f})")
    print(f"Saved results to {directory}")


if __name__ == "__main__":
    main()
