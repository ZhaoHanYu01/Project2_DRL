# Multiplayer Snake

A multiplayer Snake game with a [Gymnasium](https://gymnasium.farama.org/) interface.

![Four snakes on a 20x20 board in the game window](assets/screenshot.png)

## JupyterHub Installation

The project is managed with [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --extra fast
uv run python -m ipykernel install --user --name drl-project
```

`fast` installs Numba, a just-in-time compiler that makes the game faster. The second line
registers this environment as a kernel, so that you can use it in a notebook.

## Local Installation

On a machine of your own, add the `local` extra, which for example brings JupyterLab.

```bash
uv sync --extra fast --extra local
uv run jupyter lab
```

Numba has no build for some machines, Intel Macs among them. So if `fast` fails to install — drop it.
The game is typically 20–30% slower.

## Quick Start: Play

On the JupyterHub, run inside the *Desktop Terminal*, not the normal *Terminal*.

```bash
uv run python scripts/play.py                       # play yourself, against three bots
uv run python scripts/play.py --config solo-4x4     # play a registered configuration
uv run python scripts/play.py --watch               # watch the bots play
```

`--tps` sets the speed (default 4 ticks per second), and `--help` lists every option.
Steer with the arrow keys or WASD.

## Quick Start: Gymnasium Environment

The `SnakeEnv` environment has a few parameters, including the [opponents](#bots), the board `width` and `height`,
the `initial_length` of a snake and the game duration in `max_ticks`. See [arguments](#arguments) for details.

```python
from snake.env import SnakeEnv

env = SnakeEnv(opponents=("greedy", "survival", "random"), width=20, height=20)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

[Configurations](#registered-configurations) of these parameters are registered with Gymnasium:

```python
import gymnasium as gym
import snake.env  # registers the configurations, e.g. "snake/solo-4x4"

env = gym.make("snake/solo-4x4")
```

## Repository Layout

```
src/snake/
  core/      the board and the rules of one step
  control/   seats: bots, external input, human input; the observation
  runner/    the real-time loop and the pygame window
  env/       the Gymnasium environment, its events and its registered configurations
scripts/     play
project_NN/  a project assignment sheet (assignment.pdf), its notebook and helper scripts
```

## The Gymnasium Environment

| | |
| --- | --- |
| Action Space | `Discrete(4)` |
| Observation Space | `Box(0, 6, (height, width), int8)` |
| import | `gym.make("snake/solo-4x4")` |

### Description

- A grid world; every snake moves one cell per tick, all at the same time.
- Food appears on free cells over time. Eating it scores and grows the snake by one cell.
- A snake dies by moving into the border, any snake's body (its own included) or a dead snake's
  remains. Dead snakes stay on the board as obstacles.
- Heads meeting in the same cell: all of them die.
- Moving into a tail cell that is vacated this tick is legal, unless its snake is growing.
- Reversing into your own neck (a 180° turn) is fatal, like any other collision.
- Up to four players per round: you and up to three opponents.

### Action Space

The direction to move in on the board, whatever your snake's heading:

- `0`: up
- `1`: right
- `2`: down
- `3`: left

### Observation Space

The whole board as an `int8` grid of shape `(height, width)`, in the same orientation for every
snake: it is neither centred on your snake nor turned with it. Only the codes depend on who
looks: your snake is `3`/`4`, every other snake `5`/`6`.

| code | cell | code | cell |
| --- | --- | --- | --- |
| 0 | empty | 4 | your head |
| 1 | food | 5 | opponent body |
| 2 | obstacle (a dead snake) | 6 | opponent head |
| 3 | your body | | |

### Rewards

The reward mirrors the game's score: each step pays exactly what it adds to your score, whose
running total is `info["score"]`.

The score is customizable with two [arguments](#arguments): `food_reward` per food eaten (`+1` by
default) and `death_reward` on death (`-10` by default). A registered configuration may set them
differently: `snake/solo-4x4` scores `0` for dying, so its score is the food eaten.

Any other reward is yours to build, as a `gym.Wrapper` that reads the [information](#information)
each step returns: `info["events"]` for what happened to your snake, and `info["opponent_scores"]`
for how you rank.

### Starting State

Every snake starts in a straight line, `initial_length` cells long, in its own quadrant of the
board. The four openings are quarter turns of each other, and every reset deals them out at
random: your snake can start in any of them. `initial_food` food items lie on random free cells.

### Episode End

- Termination: your snake dies. The step that kills it pays `death_reward` and nothing else: a
  dying snake cannot eat. Only your own snake ends the episode. If every opponent dies,
  you play on alone.
- Truncation: `max_ticks` ticks have been played and your snake is still alive.


### Information

`reset` and `step` return an `info` dict with these keys:

- `score`: your score so far in this episode — the game's, unaffected by any reward wrapper
- `events`: what happened to your snake in this step, a tuple of `"ate"` and `"died"`; empty
  after `reset`
- `tick`: the number of ticks played in this episode
- `length`: your snake's length
- `n_alive`: how many snakes are alive, yours included
- `opponent_scores`: every opponent's score so far, highest first; `()` when you play alone.
  They are all final once the episode is truncated or `n_alive` is `0`. An opponent still alive
  when your snake dies goes on scoring after your episode ends.

### Arguments

```python
env = SnakeEnv(
    opponents=("greedy", "greedy", "greedy"),
    width=20,
    height=20,
    initial_length=3,
    max_length=None,
    food_spawn_prob=0.05,
    max_food=None,
    initial_food=None,
    food_reward=1.0,
    death_reward=-10.0,
    max_ticks=1000,
    seed=None,
    render_mode=None,
)
```

- `opponents`: up to three, each a shipped bot's name or a custom bot (see [Bots](#bots)); `()`
  plays alone.
- `width`, `height`: the board size.
- `initial_length`: every snake's length at the start.
- `max_length`: caps growth; a snake at the cap still eats and scores, but no longer grows.
  `None` is uncapped.
- `food_spawn_prob`: the chance per tick that a food item appears, while fewer than `max_food`
  lie on the board.
- `max_food`, `initial_food`: the most food on the board at once, and the food at the start;
  `None` is one per player.
- `food_reward`, `death_reward`: the score, see [Rewards](#rewards).
- `max_ticks`: the tick budget; `None` plays until your snake dies.
- `seed`: seeds the board and the opponents the environment builds; `env.reset(seed=...)`
  reseeds both.
- `render_mode`: `"human"` shows the game in a window as it is played.

### Registered Configurations

Ready-made configurations of `SnakeEnv` are registered with Gymnasium, each under its own id
`snake/<name>` and each setting its own arguments, so `gym.make("snake/<name>")` builds a
`SnakeEnv` with exactly those, e.g. `snake/solo-4x4`: a single snake on a 4x4 board, as used in
Project 01. Arguments passed to `gym.make` override the configuration's,
as in `gym.make("snake/solo-4x4", seed=0, render_mode="human")`.
`snake.env.ENV_REGISTRY` lists every registered configuration with its arguments.

## Bots

### Shipped Bots

Three bots ship with the game; name them as opponents:

| bot | plays for | how |
| --- | --- | --- |
| `random` | nothing | moves at random; the floor to beat |
| `greedy` | food | shortest path to the nearest food; eats fast, dies young |
| `survival` | staying alive | keeps its tail reachable, avoids head-ons, steers around food |

### Custom Bots (Optional)

Any object with a `decide(obs)` method that returns an action can be an opponent. `obs` is
exactly the environment's [observation](#observation-space), with the bot's own snake as `3`/`4`.
Here's for example how you can use a previously trained agent as bot:

```python
class AgentBot:
    def __init__(self, info):
        """Built once per seat; info is its SeatInfo: board size, number of players, seed."""
        self.agent = ...  # load your trained agent from a file

    def decide(self, obs):
        """Called every tick: return the action for this seat."""
        return self.agent.forward(obs, deterministic=True)


env = SnakeEnv(opponents=(AgentBot, "greedy"))
```

### Custom Bots in the Window (Optional)

`scripts/play.py` takes a custom bot as a file, `FILE.py:NAME`, wherever it takes a bot's name.
`NAME` is called with the seat's `SeatInfo`, like `AgentBot` above, and defaults to `make_agent`,
so a project's `handin.py` works as it is:

```bash
uv run python scripts/play.py --watch project_02/handin.py                      # watch it
uv run python scripts/play.py --opponents project_02/handin.py:MyAgent,greedy   # play against it
```

The file is imported from its own directory, as in the hand-in, so the modules next to it
(`scripts/` among them) import as they do there.
