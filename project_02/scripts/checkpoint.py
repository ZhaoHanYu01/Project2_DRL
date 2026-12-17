"""Checkpoints for Project 02: a network's weights saved to a file, and loaded into a new agent.
``02-checkpoint-notebook.ipynb`` plays both through."""

import torch
from torch import nn


def save_weights(module: nn.Module, path) -> None:
    """Write the weights of `module`, a network or any other ``nn.Module``, to the file `path`.

    Only the weights are written, not the module's code. A whole agent saved with
    ``torch.save(agent, path)`` loads only where its class can be imported under the same
    name, which a hand-in does not promise.

    The file holds them as CPU tensors, wherever `module` is: weights written from a GPU as
    they are can only be read back on a machine that has one, unless whoever reads them
    asks for another device."""
    torch.save({name: weights.cpu() for name, weights in module.state_dict().items()}, path)


def load_weights(module: nn.Module, path) -> None:
    """Load the weights in the file `path` into `module`, in place.

    They arrive on the device `module` is on. A file of weights that was written from a GPU
    by other means than `save_weights` loads on a machine without one too."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    try:
        module.load_state_dict(weights)
    except RuntimeError as error:
        error.add_note(
            f"The weights in {path} do not fit this network.\n"
            "It must be built as the one they were saved from: the same layers, of the same "
            "sizes.\nA dense layer's size follows from the board's."
        )
        raise
