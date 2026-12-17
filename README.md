# Multiplayer Snake

A multiplayer Snake game with a [Gymnasium](https://gymnasium.farama.org/) interface.

![Four snakes on a 20x20 board in the game window](assets/screenshot.png)

## JupyterHub Installation

The project is managed with [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --extra fast
uv run python -m ipykernel install --user --name drl-project --env OMP_NUM_THREADS 8
```

`fast` installs Numba, a just-in-time compiler that makes the game faster. The second line
registers this environment as a kernel, so that you can use it in a notebook, and limits the
kernel to 8 threads (see below).

Project 02 also needs PyTorch, the `deep` extra. Name every extra you want in the same command,
since `uv sync` removes the ones it is not given:

```bash
uv sync --extra fast --extra deep
```

A JupyterHub session may use only a part of its machine's CPU cores, and how many is not
guaranteed. PyTorch counts the machine's cores, starts a thread for each, and can then train ten
times slower than with 8 threads. The kernel's `OMP_NUM_THREADS` prevents that. If you registered
the kernel without it, run the second line above again and restart the kernel. A script started
from a terminal does not run in the kernel, so set the variable there yourself:

```bash
OMP_NUM_THREADS=8 uv run python train.py
```

## Local Installation

On a machine of your own, add the `local` extra, which for example brings JupyterLab (and
`--extra deep` for Project 02).

```bash
uv sync --extra fast --extra local
uv run jupyter lab
```

Numba has no build for some machines, Intel Macs among them. So if `fast` fails to install — drop it.
The game is typically 20–30% slower.

## Quick Start: Play

On the JupyterHub, run inside the *Desktop Terminal*, not the normal *Terminal*.

```bash
uv run python scripts/play.py                              # play yourself, against three bots
uv run python scripts/play.py --config tournament-14x14    # play a registered configuration
uv run python scripts/play.py --watch                      # watch the bots play
```

`--tps` sets the speed (default 4 ticks per second), and `--help` lists every option.
Your snake moves forward by itself. Turn it with the left and right arrow keys (or A and D): a
turn is relative to the way the snake is heading, not to the screen.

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
import snake.env  # registers the configurations, e.g. "snake/tournament-14x14"

env = gym.make("snake/tournament-14x14")
```

## Repository Layout

```
src/snake/
  core/      the board and the rules of one step
  control/   seats: bots, external input, human input; the observation
  runner/    the real-time loop and the pygame window
  env/       the Gymnasium environment, its events and its registered configurations
scripts/     play
project_NN/  a project assignment sheet (NN-assignment.pdf), its notebooks and helper scripts
```

## The Gymnasium Environment

| | |
| --- | --- |
| Action Space | `Discrete(3)` |
| Observation Space | `Box(0, 6, (2, height, width), int8)` |
| import | `gym.make("snake/tournament-14x14")` |

### Description

- A grid world; every snake moves one cell per tick, all at the same time: forward, or after a
  turn to its left or right. No snake can turn back.
- Food appears on free cells over time. Eating it scores and grows the snake by one cell.
- A snake dies by moving into the border, any snake's body (its own included) or a dead snake's
  remains. Dead snakes stay on the board as obstacles.
- Heads meeting in the same cell: all of them die.
- Moving into a tail cell that is vacated this tick is legal, unless its snake is growing.
- Up to four players per round: you and up to three opponents.

### Action Space

Three actions, relative to the way your snake is heading:

- `0`: forward
- `1`: turn left
- `2`: turn right

In Project 01, an action named a direction on the board instead; see [Project 01](#project-01).

### Observation Space

The last two grids of the board as an `int8` array of shape `(2, height, width)`: `obs[1]` is
the board as it stands, `obs[0]` the board one tick earlier. Right after a reset both are the
opening. A grid is the whole board in the same orientation for every snake. The codes depend on who looks: your snake is
`3`/`4`, every other snake `5`/`6`.

| code | cell | code | cell |
| --- | --- | --- | --- |
| 0 | empty | 4 | your head |
| 1 | food | 5 | opponent body |
| 2 | obstacle (a dead snake) | 6 | opponent head |
| 3 | your body | | |

There are two grids because one does not always show which way a snake is heading. Usually the
one cell of your own body beside your head is the neck, and your snake is heading away from it,
but a snake curled up beside its own head has more than one such cell. The step a head took from
`obs[0]` to `obs[1]` is its snake's heading, for your snake and for every other. In a round's
first observation no head has moved yet; every snake is still straight there (see
[Starting State](#starting-state)) and heads away from its neck.

In Project 01, an observation was one grid, the board as it stands; see [Project 01](#project-01).

### Rewards

The reward mirrors the game's score: each step pays exactly what it adds to your score, whose
running total is `info["score"]`.

The score is customizable with two [arguments](#arguments): `food_reward` per food eaten (`+1` by
default) and `death_reward` on death (`0` by default, so the score is the food eaten). A registered
configuration may set them differently.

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
    death_reward=0.0,
    max_ticks=1000,
    seed=None,
    render_mode=None,
)
```

- `opponents`: up to three, each a shipped bot's name, a trained agent or a custom bot (see
  [Bots](#bots)); `()` plays alone.
- `width`, `height`: the board size.
- `initial_length`: every snake's length at the start, at least `2`.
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
`SnakeEnv` with exactly those:

- `snake/tournament-14x14`: four snakes on a 14x14 board, as used in Project 02.
- `snake/solo-4x4`: a single snake on a 4x4 board, as used in [Project 01](#project-01).

Arguments passed to `gym.make` override the configuration's,
as in `gym.make("snake/tournament-14x14", seed=0, render_mode="human")`.
`snake.env.ENV_REGISTRY` lists every registered configuration with its arguments.

## Bots

### Shipped Bots

Four bots ship with the game; name them as opponents:

| bot | plays for | how |
| --- | --- | --- |
| `random` | nothing | moves at random; the floor to beat |
| `greedy` | food | shortest path to the nearest food; eats fast, dies young |
| `survival` | staying alive | keeps its tail reachable, avoids head-ons, steers around food |
| `advanced` | the score | eats only food it can get away from, and claims space otherwise |

### Trained Agents as Opponents (Optional)

A trained agent can be an opponent too: any object with a `forward(observation, deterministic)`
method, like the `Agent` of Project 02's `scripts/agent.py`. Pass the agent, its class, or a
function that loads it, like the `load_agent` of Project 02's hand-in:

```python
from handin import load_agent  # in project_02/

env = gym.make("snake/tournament-14x14", opponents=(load_agent, load_agent, "advanced"))
```

In every tick the agent is asked for `forward(obs, deterministic=True)`. `obs` is exactly the
environment's [observation](#observation-space), with the agent's own snake as `3`/`4`.

A class or a function gives every seat an agent of its own. If one built agent sits in several
seats, or if the agent you are training is also one of its own opponents, it is asked for each
of these snakes in every tick. That is fine for an agent that keeps nothing between ticks. An
agent that remembers its own snake mixes them up.

### Custom Bots (Optional)

Any object with a `decide(obs)` method that returns one of the three [actions](#action-space)
can be an opponent as well. `obs` is again the observation, with the bot's own snake as `3`/`4`;
`obs[-1]` is the board as it stands.

```python
class MyBot:
    def __init__(self, info):
        """Built once per seat; info is its SeatInfo: board size, number of players, seed."""
        self.rng = np.random.default_rng(info.seed)

    def decide(self, obs):
        """Called every tick: return the action for this seat."""
        return int(self.rng.integers(3))


env = SnakeEnv(opponents=(MyBot, "greedy"))
```

### Agents and Custom Bots in the Window (Optional)

`scripts/play.py` takes an agent or a custom bot as a file, `FILE.py`, wherever it takes a
bot's name. It plays the agent that the file's `load_agent()` returns, so a project's `handin.py`
works as it is. `FILE.py:NAME` names another class or function of the file instead:

```bash
uv run python scripts/play.py --watch project_02/handin.py          # watch your hand-in
uv run python scripts/play.py --opponents my_bots.py:MyBot,greedy   # play against a custom bot
```

The file is imported from its own directory, as in the hand-in, so the modules next to it
(`scripts/` among them) import as they do there.

## Project 01

Project 01 was written for an earlier version of the game, in which an action named a direction
on the board (up, right, down, left) and an observation was a single grid. That version is kept
under the tag `project-01`:

```bash
git checkout project-01   # the version Project 01 runs on
git checkout main         # back to the current version
```
