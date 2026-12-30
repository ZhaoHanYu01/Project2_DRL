from collections import deque
import numpy as np

from scripts.features import STEPS, heading
from snake.control import OBS_FOOD, OBS_SELF_HEAD, PASSABLE, OBS_OPP_HEAD
from snake.control.actions import direction_after

N_FEATURES = 5
AREA_CAP = 20

def neighbours(r, c, height, width):
    """Return all valid diagonal neighbours of a cell."""

    adjacent = []

    for dy, dx in STEPS:

        nr = r + dy
        nc = c + dx

        if 0 <= nr < height and 0 <= nc < width:
            adjacent.append((nr, nc))

    return adjacent

def reachable_area(board, start_r, start_c):
    """Count reachable cells using BFS, capped at AREA_CAP."""

    height, width = board.shape

    # Initialize the starting position
    start = (start_r, start_c)

    # Keep track of discovered cells
    visited = {start}

    # FIFO queue for BFS
    queue = deque([start])

    while queue:

        # Get the next cell to explore
        r, c = queue.popleft()

        # Explore adjacent cells
        for nr, nc in neighbours(r, c, height, width):

            # Skip previously discovered cells
            if (nr, nc) in visited:
                continue

            # Skip occupied cells
            if board[nr, nc] not in PASSABLE:
                continue

            # Register the newly discovered cell
            visited.add((nr, nc))

            # Stop once enough space has been found
            if len(visited) >= AREA_CAP:
                return AREA_CAP

            # Explore this cell later
            queue.append((nr, nc))

    return len(visited)

def encode(obs):
    rows = np.zeros((3, N_FEATURES), dtype=np.float32)

    facing = int(heading(obs))

    if facing == -1:
        return rows

    board = obs[-1]
    height, width = board.shape

    y, x = np.argwhere(board == OBS_SELF_HEAD)[0]

    for action in range(3):
        direction = direction_after(action, facing)

        dy, dx = STEPS[direction]

        r = y + dy
        c = x + dx

        # Check whether the destination is inside the board
        if not (0 <= r < height and 0 <= c < width):
            continue

        # Check whether the destination is currently open
        if board[r, c] not in PASSABLE:
            continue

        # Feature 0: Open destination
        rows[action, 0] = 1.0

        # Feature 1: Food immediately available
        rows[action, 1] = float(board[r, c] == OBS_FOOD)

        # Get neighbours of the proposed destination
        adjacent = neighbours(r, c, height, width)

        # Feature 2: Head-on collision risk
        rows[action, 2] = float(any(board[nr, nc] == OBS_OPP_HEAD for nr, nc in adjacent))

        # Feature 3: Available exits
        available_exits = sum(board[nr, nc] in PASSABLE for nr, nc in adjacent)
        rows[action, 3] = available_exits / 3.0

        # Feature 4: Reachable area using BFS
        area = reachable_area(board, r, c)
        rows[action, 4] = area / AREA_CAP

    return rows