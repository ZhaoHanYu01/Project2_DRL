"""The board state: a bundle of preallocated NumPy arrays.

Nothing here allocates during a step. Each snake owns a fixed-size ring buffer big enough
for the longest snake the board could ever hold (``height * width`` cells), so growing is
just "do not advance the tail" and the length is only ever an integer.
"""

from dataclasses import dataclass

import numpy as np

from .constants import (
    BODY_BASE,
    DOWN,
    DX,
    DY,
    EMPTY,
    FOOD,
    LEFT,
    N_DIRECTIONS,
    RIGHT,
    UP,
)


@dataclass
class GameState:
    """Raw board arrays. Held by ``Board``; passed field-by-field into the jitted step."""

    grid: np.ndarray  # (height, width) int16 -- see constants for the cell codes
    bodies: np.ndarray  # (n_players, capacity) int64 -- ring buffer of flat cell indices
    head_ptr: np.ndarray  # (n_players,) int64 -- index into bodies holding the head
    length: np.ndarray  # (n_players,) int64 -- current snake length
    alive: np.ndarray  # (n_players,) uint8
    direction: np.ndarray  # (n_players,) int64 -- current heading
    n_food: int  # number of food items currently on the grid

    @property
    def height(self) -> int:
        return self.grid.shape[0]

    @property
    def width(self) -> int:
        return self.grid.shape[1]

    @property
    def n_players(self) -> int:
        return self.alive.shape[0]

    def head_cell(self, p: int) -> int:
        """Flat index of player ``p``'s head."""
        return int(self.bodies[p, self.head_ptr[p]])

    def tail_cell(self, p: int) -> int:
        """Flat index of player ``p``'s tail."""
        capacity = self.bodies.shape[1]
        return int(self.bodies[p, (self.head_ptr[p] - self.length[p] + 1) % capacity])

    def body_cells(self, p: int) -> list[int]:
        """Player ``p``'s occupied cells, tail first."""
        capacity = self.bodies.shape[1]
        start = self.head_ptr[p] - self.length[p] + 1
        return [int(self.bodies[p, (start + k) % capacity]) for k in range(self.length[p])]

    def copy(self) -> "GameState":
        return GameState(
            grid=self.grid.copy(),
            bodies=self.bodies.copy(),
            head_ptr=self.head_ptr.copy(),
            length=self.length.copy(),
            alive=self.alive.copy(),
            direction=self.direction.copy(),
            n_food=self.n_food,
        )


N_START_ANCHORS = 4


def start_anchors(height: int, width: int) -> tuple[tuple[int, int, int], ...]:
    """The four openings as ``(head_y, head_x, heading)``, one per quadrant.

    Each is the last one turned a quarter about the board's centre -- exactly, on a square
    board: the far anchors are mirrored (``height - 1 - y``), not scaled (``0.75 * height``),
    which would put them a cell nearer their walls. So every opening has the same room, and a
    snake fits one opening exactly when it fits all four.
    """
    near_y, near_x = height // 4, width // 4
    far_y, far_x = height - 1 - near_y, width - 1 - near_x
    return (
        (near_y, near_x, RIGHT),
        (near_y, far_x, DOWN),
        (far_y, far_x, LEFT),
        (far_y, near_x, UP),
    )


def create_state(
    width: int,
    height: int,
    n_players: int,
    initial_length: int,
    rng: np.random.Generator,
    initial_food: int,
) -> GameState:
    """Build a fresh board with every snake placed and the opening food scattered.

    Which seat gets which opening is shuffled on every call -- the first draw from ``rng``,
    before the food -- so a seat learns where it starts from its first observation, never from
    its index. A policy trained in seat 0 has then met every opening a tournament seat can get.
    """
    if not 1 <= n_players <= N_START_ANCHORS:
        raise ValueError(f"n_players must be 1..{N_START_ANCHORS}, got {n_players}")
    if initial_length < 1:
        raise ValueError(f"initial_length must be >= 1, got {initial_length}")

    # Every opening is checked, not only the ones drawn, so whether a board is too small does not
    # depend on the seed.
    openings = []
    for hy, hx, heading in start_anchors(height, width):
        # The body trails behind the head, i.e. opposite the heading.
        back_y, back_x = -int(DY[heading]), -int(DX[heading])
        cells = []
        for k in range(initial_length):
            y, x = hy + back_y * k, hx + back_x * k
            if not (0 <= y < height and 0 <= x < width):
                raise ValueError(
                    f"board {width}x{height} is too small to place a snake of length "
                    f"{initial_length} in every quadrant"
                )
            cells.append(y * width + x)
        openings.append((heading, cells))
    if n_players > 1 and len({c for _, cells in openings for c in cells}) < sum(
        len(cells) for _, cells in openings
    ):
        raise ValueError(f"board {width}x{height} is too small to keep {n_players} snakes apart")

    order = rng.permutation(N_START_ANCHORS)

    capacity = height * width
    grid = np.full((height, width), EMPTY, dtype=np.int16)
    bodies = np.zeros((n_players, capacity), dtype=np.int64)
    head_ptr = np.zeros(n_players, dtype=np.int64)
    length = np.full(n_players, initial_length, dtype=np.int64)
    alive = np.ones(n_players, dtype=np.uint8)
    direction = np.zeros(n_players, dtype=np.int64)

    for p in range(n_players):
        heading, cells = openings[order[p]]
        direction[p] = heading

        # bodies is ordered oldest -> newest, so the head lands last.
        for k, cell in enumerate(reversed(cells)):
            bodies[p, k] = cell
            grid[cell // width, cell % width] = BODY_BASE + p
        head_ptr[p] = initial_length - 1

    state = GameState(
        grid=grid,
        bodies=bodies,
        head_ptr=head_ptr,
        length=length,
        alive=alive,
        direction=direction,
        n_food=0,
    )
    for _ in range(initial_food):
        if not spawn_food(state, rng):
            break
    return state


def spawn_food(state: GameState, rng: np.random.Generator) -> bool:
    """Place one food item on a uniformly chosen empty cell. False if the board is full."""
    empty_y, empty_x = np.nonzero(state.grid == EMPTY)
    if empty_y.size == 0:
        return False
    k = int(rng.integers(empty_y.size))
    state.grid[empty_y[k], empty_x[k]] = FOOD
    state.n_food += 1
    return True


def reverse(direction: int) -> int:
    """The 180-degree turn away from ``direction``."""
    return (direction + 2) % N_DIRECTIONS
