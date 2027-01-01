from collections import deque
import numpy as np

from scripts.features import STEPS, heading
from snake.control import OBS_FOOD, OBS_SELF_HEAD, PASSABLE, OBS_OPP_HEAD, OBS_SELF_BODY
from snake.control.actions import direction_after
from snake.core import board

N_FEATURES = 7
MIN_AREA_CAP = 20
FOOD_DECAY = 0.8

def neighbours(r, c, height, width):
    """Return all valid orthogonal neighbours of a cell."""

    adjacent = []

    for dy, dx in STEPS:

        nr = r + dy
        nc = c + dx

        if 0 <= nr < height and 0 <= nc < width:
            adjacent.append((nr, nc))

    return adjacent

def explore(board, start_r, start_c, has_food, area_cap):
    """Calculate reachable area, shortest food distance and tail reachability."""

    height, width = board.shape

    start = (start_r, start_c)

    visited = {start}

    queue = deque([(start_r, start_c, 0)])

    food_distance = None
    tail_reachable = False

    while queue:

        r, c, distance = queue.popleft()

        # Detect nearest reachable food
        if food_distance is None and board[r, c] == OBS_FOOD:
            food_distance = distance

        # Early termination
        if tail_reachable and len(visited) >= area_cap and (food_distance is not None or not has_food):
            break

        # Explore neighbours
        for nr, nc in neighbours(r, c, height, width):

            if (nr, nc) in visited:
                continue

            # Only the tail can have just one neighbouring snake segment.
            if not tail_reachable and board[nr, nc] == OBS_SELF_BODY:
                tail_reachable = sum(
                    board[cell] in (OBS_SELF_HEAD, OBS_SELF_BODY)
                    for cell in neighbours(nr, nc, height, width)
                ) == 1

            if board[nr, nc] not in PASSABLE:
                continue

            visited.add((nr, nc))

            queue.append((nr, nc, distance + 1))

    area = min(len(visited), area_cap)

    return area, food_distance, tail_reachable


def encode(obs):
    """Extract six action-relative features from a Snake observation."""

    rows = np.zeros((3, N_FEATURES), dtype=np.float32)

    # Determine current heading
    facing = int(heading(obs))

    # Dead snake
    if facing == -1:
        return rows

    # Current board
    board = obs[-1]
    height, width = board.shape

    # Calculate current snake length    
    length = 1 + np.count_nonzero(board == OBS_SELF_BODY)

    # Dynamic BFS area cap
    area_cap = max(MIN_AREA_CAP, length + 1)

    # Check whether food exists
    has_food = np.any(board == OBS_FOOD)

    # Find our snake's head
    y, x = np.argwhere(board == OBS_SELF_HEAD)[0]

    # Evaluate forward, left and right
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

        # BFS for remaining features
        area, food_distance, tail_reachable = explore(board, r, c, has_food, area_cap)

        # Feature 4: Dynamic reachable area
        rows[action, 4] = area / area_cap

        # Feature 5: Food proximity
        if food_distance is not None:
            rows[action, 5] = FOOD_DECAY ** food_distance

        # Feature 6: Snake tail reachability
        rows[action, 6] = float(tail_reachable)
    
    return rows
