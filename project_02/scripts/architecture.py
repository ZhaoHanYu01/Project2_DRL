"""A convolutional network for Project 02: `make_cnn` builds one, from the one-hot planes of a
grid to one value per action. ``02-architecture-notebook.ipynb`` introduces its layers and
trains such a network on a task on Snake boards."""

import torch
from torch import nn

from snake.control import N_OBS_CODES
from scripts.move_features import N_FEATURES


def make_cnn(shape, n_outputs, channels=(16,), strides=(2,), hidden=(), in_channels=N_OBS_CODES):
    """A fresh convolutional network: the planes ``(B, in_channels, H, W)`` of grids of `shape`,
    ``(H, W)``, to `n_outputs` values.

    `channels` and `strides` have one entry per convolutional layer, its number of filters and
    its stride. `hidden` has one entry per dense layer between those and the outputs, its
    number of units. `in_channels` is the number of planes the network reads: 7 for one grid,
    14 for the two grids of an observation (``one_hot(observations).flatten(1, 2)``)."""
    layers, n_in = [], in_channels
    for n_filters, stride in zip(channels, strides, strict=True):
        layers += [nn.Conv2d(n_in, n_filters, 3, stride=stride, padding=1), nn.ReLU()]
        n_in = n_filters
    layers.append(nn.Flatten())
    with torch.no_grad():  # how many numbers the maps are, flattened: run them once
        n_in = nn.Sequential(*layers)(torch.zeros(1, in_channels, *shape)).shape[1]
    for n_units in hidden:
        layers += [nn.Linear(n_in, n_units), nn.ReLU()]
        n_in = n_units
    return nn.Sequential(*layers, nn.Linear(n_in, n_outputs))

class MoveNet(nn.Sequential):
    """Shared MLP that estimates a Q-value for each candidate action."""

    def __init__(self):
        super().__init__(
            nn.Linear(N_FEATURES, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, rows):
        return super().forward(rows).squeeze(-1)
