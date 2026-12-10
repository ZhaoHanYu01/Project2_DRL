"""Hand-in for Project 02: your trained agent and the function that loads it.

The assignment sheet (2.1) says what to hand in and how we run it. What is easy to get wrong:

Keep the name and the signature of `load_agent`, and load your trained weights in it, not in the
first `forward`: a decision runs against the clock, `load_agent` does not. We may call it again
between rounds.

`forward` is not told where a round starts or ends. If it misses the time limit, your snake moves
forward in that tick, and your agent may not be shown every observation.

Load files by a path relative to this one, ``Path(__file__).with_name(...)``, and put everything
this file imports into your zip, the ``scripts/`` folder included.

To watch your hand-in play before you hand it in, run from the repository's root:

    uv run python scripts/play.py --config tournament-14x14 --watch project_02/handin.py
"""

from scripts.agent import Agent


def load_agent() -> Agent:
    """Your agent with its trained weights loaded."""
    raise NotImplementedError
