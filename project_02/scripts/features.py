"""Views and features for Project 02: the game's observation, turned into what a network learns
from more easily. ``02-features-notebook.ipynb`` shows them on a board."""

import numpy as np
import torch
from scripts.agent import Agent

from snake.control import N_OBS_CODES, OBS_OBSTACLE, OBS_SELF_BODY, OBS_SELF_HEAD

# One step in each direction as (rows, columns), clockwise from up: a heading is an index here.
STEPS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def _batch(observation) -> np.ndarray:
    """`observation` as a batch ``(n, grids, H, W)``, whatever comes before its last three axes."""
    observation = np.asarray(observation)
    if observation.ndim < 3:
        raise ValueError(
            f"an array of shape {observation.shape}: an observation is the last two grids, "
            "(2, H, W), or a batch of them"
        )
    return observation.reshape(-1, *observation.shape[-3:])


def _heads(grids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each grid of ``(n, H, W)``: whether your snake has a head on it, and its row and
    column (0 and 0 where it has none: the snake is dead)."""
    found = (grids == OBS_SELF_HEAD).reshape(len(grids), -1)
    rows, columns = np.divmod(found.argmax(axis=1), grids.shape[-1])
    return found.any(axis=1), rows, columns


def heading(observation: np.ndarray) -> int | np.ndarray:
    """The way your snake is heading: 0 up, 1 right, 2 down, 3 left, and -1 once it is dead.
    One number for one observation, an array of them for a batch.

    It is the step the head took from the older grid to the newer one. A round's first
    observation holds the opening twice and no step. There the snake is straight, so the one
    cell of its own body beside the head is its neck, and it heads away from it.
    """
    batch = _batch(observation)
    now = batch[:, -1]
    alive, row, column = _heads(now)
    was_alive, last_row, last_column = _heads(batch[:, 0])
    dy, dx = row - last_row, column - last_column
    moved = alive & was_alive & ((dy != 0) | (dx != 0))
    if (moved & (abs(dy) + abs(dx) != 1)).any():
        raise ValueError(
            "the head moved by more than one cell: are these two grids consecutive ticks of "
            "one round?"
        )
    headings = np.where(dx == 0, dy + 1, 2 - dx)  # the index of the step (dy, dx) in STEPS
    headings[~alive] = -1

    # Where the head has not moved, a round's first observation: which of the four cells
    # around it holds the snake's own body.
    height, width = now.shape[-2:]
    for i in np.flatnonzero(alive & ~moved):
        y, x = int(row[i]), int(column[i])
        behind = [
            direction
            for direction, (sy, sx) in enumerate(STEPS)
            if 0 <= y - sy < height
            and 0 <= x - sx < width
            and now[i, y - sy, x - sx] == OBS_SELF_BODY
        ]
        if len(behind) != 1:
            raise ValueError(
                f"the head has not moved and {len(behind)} cells of the snake's own lie beside "
                "it: this observation shows no heading. No round opens like that; was it built "
                "by hand?"
            )
        headings[i] = behind[0]
    return headings.reshape(np.shape(observation)[:-3])[()]


def centred(observation: np.ndarray) -> np.ndarray:
    """`observation` with your snake's head at the centre: ``(..., 2, 2H-1, 2W-1)``.

    Both grids are shifted alike, by what puts the newer grid's head at the centre, so a cell
    of one is still the same cell of the board in the other. The view is large enough to hold
    the whole board wherever the head is. Cells off the board are obstacles: the border becomes
    cells like any other that kill.

    A dead snake has no head to centre on, and its view comes back empty (all zeros). That is
    an episode's last observation, on which no action is chosen.
    """
    batch = _batch(observation)
    height, width = batch.shape[-2:]
    alive, row, column = _heads(batch[:, -1])
    view = np.full((*batch.shape[:2], 2 * height - 1, 2 * width - 1), OBS_OBSTACLE, batch.dtype)
    # The board goes where its head's cell lands on the centre, (height - 1, width - 1).
    tops, lefts = (height - 1 - row).tolist(), (width - 1 - column).tolist()
    for i, (top, left) in enumerate(zip(tops, lefts, strict=True)):
        view[i, :, top : top + height, left : left + width] = batch[i]
    view[~alive] = 0
    return view.reshape(*np.shape(observation)[:-2], *view.shape[-2:])


def current(observation):
    """The newer of the two grids alone, the board as it stands: ``(..., H, W)``.

    Last in a row: `centred` takes an observation, both grids."""
    return observation[..., -1, :, :]


def one_hot(grids) -> torch.Tensor:
    """One plane per cell code in place of the codes: ``(..., H, W)`` becomes ``(..., 7, H, W)``,
    as ``float32``, on the device of `grids`. Plane ``k`` is 1 where a grid holds code ``k``.

    A batch of grids ``(B, H, W)`` becomes ``(B, 7, H, W)``, what a convolution takes. A batch of
    observations becomes ``(B, 2, 7, H, W)``; ``.flatten(1, 2)`` makes the two grids' planes
    its 14 channels.

    The planes take 28 times the room of the ``int8`` grids. Fill a replay buffer with grids,
    and call this on the batch drawn from it: as your agent's `features`, or first thing in
    the network, where `OneHot` is this function as a layer.
    """
    grids = torch.as_tensor(grids)
    codes = torch.arange(N_OBS_CODES, device=grids.device).view(-1, 1, 1)
    return (grids.unsqueeze(-3) == codes).float()


class OneHot(torch.nn.Module):
    """`one_hot` as a layer, to open a network with:

        net = nn.Sequential(OneHot(), nn.Conv2d(7, 32, 3, padding=1), nn.ReLU(), ...)

    The network then takes grids as a replay buffer holds them, a batch ``(B, H, W)`` of
    ``int8`` on the network's device, and the planes exist only while it runs. The layer has no
    weights."""

    def forward(self, grids: torch.Tensor) -> torch.Tensor:
        return one_hot(grids)


class ViewAgent(Agent):
    """`agent`, shown a view of every observation in place of the observation, as it would be
    behind an environment's observation wrappers. The functions that make the view are applied
    in the order given:

        agent = ViewAgent(MyAgent(), centred, current)

    `forward` hands `agent` one view and `update` the views of a whole rollout of the training
    loop, so `agent` never meets the game's own observation. In a hand-in, `load_agent` returns
    the wrapped agent. `one_hot` is not for this list: `agent` would keep the planes in its
    replay buffer. It makes the features of a batch of views, which is `agent`'s own part.
    """

    def __init__(self, agent, *views):
        self.agent, self.views = agent, views

    def view(self, observations):
        for view in self.views:
            observations = view(observations)
        return observations

    def forward(self, observation, deterministic: bool = False) -> int:
        return self.agent.forward(self.view(observation), deterministic=deterministic)

    def update(self, observations, *rest) -> None:
        self.agent.update(self.view(observations), *rest)
