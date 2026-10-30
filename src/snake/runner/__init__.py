"""The runner layer: when a tick happens.

``control/`` below knows how to play one tick and does not care when; ``runner/`` supplies the
clock and nothing else. That is why this is the only layer that differs between modes -- human
play, a tournament and a Gymnasium env are one ``Game`` driven by three different cadences.

``pygame_ui`` is *not* imported here on purpose. The window is one backend behind the
``Renderer``/``InputSource`` protocols, and pulling it in from the package root would make every
headless training run -- which is most of them -- pay pygame's import, and fail on a machine whose
SDL is broken, for a window it never opens.
"""

from .protocols import InputSource, Intent, NullRenderer, Renderer
from .realtime import RealtimeRunner, RoundSummary

__all__ = [
    "InputSource",
    "Intent",
    "NullRenderer",
    "RealtimeRunner",
    "Renderer",
    "RoundSummary",
]
