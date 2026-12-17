"""The Frozen Lake's helpers for ``02-dqn-notebook.ipynb``, taken from the exercises: the model of
the environment with policy evaluation and value iteration (week 4), the returns and the greedy
policy (week 5), and the plots of grid-shaped quantities. Nothing here is needed for Snake."""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Polygon, Rectangle

# Rendering a Gymnasium environment starts pygame, which looks for a sound card and a display.
# The Hub's kernel has neither, and the complaints (ALSA, XDG_RUNTIME_DIR) would land in the
# cell's output.
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


# --- the model of the environment, and what is computed from it ----------------------------------


def marginalize_env_model(env):
    """Returns p of shape (n_states, n_actions, n_states) and r of shape (n_states, n_actions)."""
    n_states, n_actions = env.observation_space.n, env.action_space.n
    p = np.zeros((n_states, n_actions, n_states))
    r = np.zeros((n_states, n_actions))
    for s in range(n_states):
        for a in range(n_actions):
            for probability, next_state, reward, _ in env.unwrapped.P[s][a]:
                p[s, a, next_state] += probability
                r[s, a] += probability * reward
    return p, r


def bellman_expectation_operator_v(env_model, policy, v, gamma):
    """Bellman expectation operator for v_pi, given a model, a policy and a value function v."""
    p, r = env_model
    n_states, n_actions = r.shape
    v_new = np.zeros(n_states)
    for s in range(n_states):
        for a in range(n_actions):
            v_new[s] += policy[s, a] * (r[s, a] + gamma * np.sum(p[s, a] * v))
    return v_new


def policy_evaluation_v(env_model, policy, gamma, max_sweeps=1000):
    """Iterative policy evaluation: apply T_pi until v stops changing; -inf where it still falls
    after `max_sweeps`."""
    theta = 1e-6
    v = np.zeros(len(env_model[1]))  # initialization with zeros
    for _ in range(max_sweeps):
        new = bellman_expectation_operator_v(env_model, policy, v, gamma)
        if np.abs(new - v).max() < theta:
            return new
        v = new
    new = bellman_expectation_operator_v(env_model, policy, v, gamma)
    return np.where(np.abs(new - v) < theta, new, -np.inf)


def bellman_optimality_operator_q(env_model, q, gamma):
    """Bellman optimality operator for q_*: back up max_a' q(s', a')."""
    p, r = env_model
    return r + gamma * p @ q.max(axis=1)


def value_iteration_q(env_model, gamma):
    """Apply T_* until a round changes nothing anymore; the q of every round."""
    theta = 1e-6
    q = np.zeros(env_model[1].shape)
    history = []
    while True:
        new = bellman_optimality_operator_q(env_model, q, gamma)
        history.append(new)
        if np.abs(new - q).max() < theta:
            return history
        q = new


def returns(rewards, gamma):
    """The discounted return from every step of an episode's rewards."""
    G = rewards.copy()
    for t in reversed(range(len(G) - 1)):
        G[t] += gamma * G[t + 1]  # G_t = R_(t+1) + gamma * G_(t+1)
    return G


def greedy_policy_improvement_q(q):
    """The greedy policy w.r.t. q: a row-wise maximum, no model needed; uniform over the
    maximizing actions."""
    best = q >= q.max(axis=1, keepdims=True) - 1e-9
    return best / best.sum(axis=1, keepdims=True)


# --- the plots -----------------------------------------------------------------------------------

GRID_SIZE = (6, 6)  # (rows, columns) of the notebook's map

# Where each action points as (column, row) offsets, in action order (left, down, right, up).
# Rows are counted from the top, as the map is printed.
_ARROWS = [(-1, 0), (0, 1), (1, 0), (0, -1)]

# The four triangles of a cell, in the same action order: the two outer corners each one adds to
# the cell center, and where its label goes.
_WEDGES = [
    ([(-0.5, -0.5), (-0.5, 0.5)], (-0.28, 0.0)),
    ([(-0.5, 0.5), (0.5, 0.5)], (0.0, 0.30)),
    ([(0.5, 0.5), (0.5, -0.5)], (0.28, 0.0)),
    ([(0.5, -0.5), (-0.5, -0.5)], (0.0, -0.30)),
]


def _split(panel):
    """A panel is either values or a ``(values, policy)`` pair."""
    return panel if isinstance(panel, tuple) else (panel, None)


def _norm(arrays, logscale):
    """One color scale for all panels, so that two value functions can be compared by eye."""
    finite = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays])
    if logscale:
        finite = finite[finite > 0]
        return LogNorm(vmin=finite.min(), vmax=finite.max())
    return Normalize(vmin=finite.min(), vmax=finite.max())


def _text_color(rgba):
    """Dark text on the light end of the color map (and off it), white on the dark end."""
    r, g, b, a = np.ravel(rgba)
    return "0.15" if a == 0 or 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else "white"


def _label(fmt, value):
    """The number as text, without the sign of a value that rounds to zero."""
    text = fmt.format(value)
    return text.lstrip("-") if float(text) == 0 else text


def _frame(ax, title, grid_size):
    n_rows, n_cols = grid_size
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def _arrows(ax, row, col, probabilities, color, y_offset=0.0):
    """One arrow per action with positive probability, faded by that probability."""
    for action, probability in enumerate(probabilities):
        if probability <= 1e-6:
            continue
        d_col, d_row = _ARROWS[action]
        ax.arrow(
            col + 0.10 * d_col,
            row + y_offset + 0.10 * d_row,
            0.19 * d_col,
            0.19 * d_row,
            head_width=0.08,
            head_length=0.08,
            length_includes_head=True,
            fc=color,
            ec=color,
            alpha=0.35 + 0.65 * probability,
        )


def plot_v(v, title="", ax=None, fmt="{:.2f}", logscale=False, norm=None, grid_size=GRID_SIZE):
    """Draw one per-state quantity on the grid; pass ``(v, policy)`` for arrows on top."""
    values, policy = _split(v)
    values = np.asarray(values, dtype=float).ravel()
    n_rows, n_cols = grid_size

    if ax is None:
        _, ax = plt.subplots(figsize=(3.4, 3.4))
    if norm is None:
        norm = _norm([values], logscale)
    cmap = plt.get_cmap("viridis")

    ax.imshow(values.reshape(n_rows, n_cols), cmap=cmap, norm=norm)

    # With a policy on top the number moves to the bottom of the cell, so that the arrows have
    # the middle of it to themselves.
    offset = 0.30 if policy is not None else 0.0
    for state in range(n_rows * n_cols):
        row, col = divmod(state, n_cols)
        color = _text_color(cmap(norm(values[state])))
        ax.text(
            col,
            row + offset,
            _label(fmt, values[state]),
            ha="center",
            va="center",
            fontsize=9,
            color=color,
        )
        if policy is not None:
            _arrows(ax, row, col, policy[state], color, y_offset=-0.10)

    return _frame(ax, title, grid_size)


def _plot_triangles(table, title, ax, fmt, norm, cmap, grid_size, figsize=(4.6, 4.6)):
    """Draw one per-state-action quantity on the grid, one triangle per action."""
    table = np.asarray(table, dtype=float)
    _, n_cols = grid_size

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    cmap = plt.get_cmap(cmap)

    for state, entries in enumerate(table):
        row, col = divmod(state, n_cols)
        for value, (corners, (dx, dy)) in zip(entries, _WEDGES):
            face = tuple(np.ravel(cmap(norm(value))))
            ax.add_patch(
                Polygon(
                    [(col, row)] + [(col + x, row + y) for x, y in corners],
                    facecolor=face,
                    edgecolor="0.85",
                    linewidth=0.5,
                )
            )
            ax.text(
                col + dx,
                row + dy,
                _label(fmt, value),
                ha="center",
                va="center",
                fontsize=7,
                color=_text_color(face),
            )

    return _frame(ax, title, grid_size)


def plot_q(q, title="", ax=None, fmt="{:.2f}", logscale=False, norm=None, grid_size=GRID_SIZE):
    """Draw an action-value function on the grid: one triangle per action, colored by value."""
    if norm is None:
        norm = _norm([np.asarray(q, dtype=float)], logscale)
    return _plot_triangles(q, title, ax, fmt, norm, "viridis", grid_size)


def plot_policy(policy, title="", ax=None, grid_size=GRID_SIZE, **_ignored):
    """Draw a policy on the grid as arrows, exactly as `plot_v` draws it on top of values."""
    policy = np.asarray(policy, dtype=float)
    n_rows, n_cols = grid_size

    if ax is None:
        _, ax = plt.subplots(figsize=(3.4, 3.4))

    for state in range(n_rows * n_cols):
        row, col = divmod(state, n_cols)
        ax.add_patch(
            Rectangle(
                (col - 0.5, row - 0.5), 1, 1, facecolor="white", edgecolor="0.85", linewidth=0.5
            )
        )
        _arrows(ax, row, col, policy[state], "0.15")

    return _frame(ax, title, grid_size)


def plot_grids(panels, ncols=4, logscale=False, plot=None, grid_size=GRID_SIZE, **kwargs):
    """Draw ``{title: v}``, ``{title: (v, policy)}`` or ``{title: q}`` in a row, on one color
    scale.

    The kind is read off the shape: one number per state is a ``v``, one per state and action a
    ``q``. Pass ``plot=plot_policy`` for a row of policies.
    """
    values = [np.asarray(_split(panel)[0], dtype=float) for panel in panels.values()]
    per_action = values[0].ndim == 2
    if plot is None:
        plot = plot_q if per_action else plot_v
    norm = None if plot is plot_policy else _norm(values, logscale)

    ncols = min(ncols, len(panels))
    nrows = -(-len(panels) // ncols)  # ceiling division
    size = 4.6 if plot is plot_q else 3.4
    width = size * grid_size[1] / grid_size[0]  # a panel keeps the map's aspect ratio
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width * ncols, (size + 0.2) * nrows), squeeze=False
    )
    for ax, (title, panel) in zip(axes.ravel(), panels.items()):
        plot(panel, title=title, ax=ax, norm=norm, grid_size=grid_size, **kwargs)
    for ax in axes.ravel()[len(panels) :]:
        ax.axis("off")
    fig.tight_layout()
    return fig
