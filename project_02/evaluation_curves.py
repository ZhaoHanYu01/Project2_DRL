"""Train Snake DQN and plot mean final scores over training steps.

Run from project_02 with
    uv run --extra deep --extra fast python evaluation_curves.py
"""

import argparse
import csv
import json
from contextlib import closing
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import snake.env  # noqa: F401 - registers the Snake environments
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
    """Report interval means. Only completed training episodes contribute scores and lengths."""
    history = []
    best_score = -np.inf
    episode_length = 0
    csv_path = directory / "scores.csv"

    def record(step, scores, lengths, totals, updates, speed):
        nonlocal best_score
        training = float(np.mean(scores)) if scores else None
        mean_length = float(np.mean(lengths)) if lengths else None
        # A blank entry means the interval had no optimizer updates.
        loss = q = grad = clipped = None
        if updates:
            loss, q, grad, clipped = (totals / updates).tolist()

        evaluation = evaluate_agent(agent, n_episodes=episodes)
        history.append((step, len(scores), training if scores else np.nan, evaluation))

        # csv.writer writes None as a blank cell. Keep a real score of zero.
        with csv_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if step == 0:
                writer.writerow([
                    "steps", "training_episodes", "training_score", "evaluation_score",
                    "epsilon", "updates", "mean_loss", "mean_q", "mean_grad_norm",
                    "clip_fraction", "mean_episode_length", "steps_per_second",
                ])
            writer.writerow([
                step, len(scores), training, evaluation, agent.epsilon, updates,
                loss, q, grad, clipped, mean_length, speed,
            ])

        if updates and evaluation >= best_score:
            save_weights(agent.q_network, directory / "best.pt")
            best_score = evaluation
            print(f"  Saved best.pt at {step:,} steps (score {evaluation:.2f})", flush=True)

        train_text = f"{training:.2f}" if scores else "--"
        message = (
            f"{step:>8,} steps | training: {train_text} ({len(scores)} games)"
            f" | evaluation: {evaluation:.2f} | epsilon: {agent.epsilon:.4f}"
        )
        if mean_length is not None:
            message += f" | length: {mean_length:.1f}"
        if speed is not None:
            message += f" | {speed:.1f} steps/s"
        if updates:
            message += (
                f" | updates: {updates} | loss: {loss:.5f} | Q: {q:.3f}"
                f" | grad: {grad:.3f} | clipped: {clipped:.1%}"
            )
        elif step:
            message += " | replay warm-up"
        print(message, flush=True)
        if step:
            save_plot(history, directory)

    def training_time():
        # Include outstanding GPU work, synchronizing only at interval boundaries.
        if agent.device.type == "cuda":
            torch.cuda.synchronize(agent.device)
        return perf_counter()

    record(0, [], [], None, 0, None)
    # Keep one generator and the current episode length across evaluation boundaries.
    rollouts = gymnasium_rollout_generator(env, agent, rollout_steps=1, seed=seed)
    with closing(rollouts):
        for start in range(0, steps, interval):
            end = min(start + interval, steps)
            scores, lengths = [], []
            totals = torch.zeros(4, device=agent.device)
            updates = 0
            started = training_time()

            for _ in range(end - start):
                rollout = next(rollouts)
                stats = agent.update(*rollout)
                if stats is not None:
                    totals.add_(stats)
                    updates += 1

                _, actions, _, terminated, truncated, infos = rollout
                episode_length += len(actions)
                if terminated[-1] or truncated[-1]:
                    scores.append(infos[-1]["score"])
                    lengths.append(episode_length)
                    episode_length = 0

            elapsed = training_time() - started
            speed = (end - start) / elapsed if elapsed > 0 else None
            record(end, scores, lengths, totals, updates, speed)

    return history


def save_plot(history, directory):
    """Refresh the learning curves from the recorded scores."""
    steps, _, training, evaluation = np.asarray(history).T
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, training, "o-", markersize=3, label="Training (with exploration)")
    ax.plot(steps, evaluation, "o--", markersize=3, label="Evaluation (greedy)")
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
    parser.add_argument("--channels", type=int, default=32, help="Base CNN width")
    parser.add_argument("--learning-starts", type=int, default=5_000, help="Number of transitions collected before learning starts")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.interval, args.episodes, args.channels) < 1:
        parser.error("steps, interval, episodes and channels must all be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be between 0 and 2**32 - 1.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Try --device cpu.")
    if not 128 <= args.learning_starts <= 100_000:
        parser.error("--learning-starts must be between 128 and 100000.")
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
        agent = DQNAgent(
            make_q_network=partial(make_q_network, channels=args.channels),
            features=features, n_actions=env.action_space.n,
            gamma=0.99, alpha=0.001, epsilon=1.0, epsilon_end=0.05,
            buffer_size=100_000, learning_starts=args.learning_starts,
            epsilon_decay_steps=100_000, batch_size=128,
            seed=args.seed, device=args.device,
            tau=0.005, train_freq=4
        )
        config = {
            **vars(args),
            "env_id": ENV_ID,
            "eval_seed": EVAL_SEED,
            "gamma": agent.gamma,
            "alpha": agent.optimizer.param_groups[0]["lr"],
            "optimizer": type(agent.optimizer).__name__,
            "batch_size": agent.batch_size,
            "buffer_size": agent.buffer.capacity,
            "tau": agent.tau,
            "max_grad_norm": agent.max_grad_norm,
            "epsilon_start": agent.epsilon_start,
            "epsilon_end": agent.epsilon_end,
            "epsilon_decay_steps": agent.epsilon_decay_steps,
            "network": str(agent.q_network),
            "train_freq": agent.train_freq,
        }
        with (directory / "config.json").open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=2)
        print(f"Device: {agent.device} | {args.episodes} greedy games per evaluation")
        history = train_single_run(
            env, agent, args.steps, args.interval, args.episodes, args.seed, directory
        )

    # Keep every run separate; never replace the competition weights beside handin.py.
    save_weights(agent.q_network, directory / "final.pt")
    before, after = history[0][-1], history[-1][-1]
    print(f"Mean evaluation score: {before:.2f} -> {after:.2f} (change {after - before:+.2f})")
    print(f"Saved results to {directory}")


if __name__ == "__main__":
    main()
