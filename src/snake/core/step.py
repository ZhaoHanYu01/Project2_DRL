"""The rules of the game, as one function.

``_step_impl`` is written in the subset of Python that numba can compile: scalar loops over
preallocated arrays, no objects, no growing lists. It is then exposed twice -- interpreted
as ``step_py`` and jitted as ``step_nb`` -- from this single source, so the two paths cannot
drift apart and the equivalence test is genuinely a test of the compiler.

Randomness is passed in, never drawn here. ``np.random`` inside an ``@njit`` function keeps
its own internal state that Python-side seeding does not reach, which would quietly break
reproducibility; taking pre-drawn uniforms as arguments instead makes the step a pure
function of its inputs.

The phase order below matters: no phase depends on the outcome of a later one, which is what
makes the result independent of player order. A sequential implementation would silently let
player 0 win every head-on collision.
"""

import numpy as np

from .constants import (
    BODY_BASE,
    DX,
    DY,
    EMPTY,
    FOOD,
    N_DIRECTIONS,
    OBSTACLE,
)


def _step_impl(
    grid,
    bodies,
    head_ptr,
    length,
    alive,
    direction,
    actions,
    food_spawn_prob,
    max_food,
    max_length,
    food_reward,
    death_reward,
    n_food,
    rand_spawn,
    rand_cell,
    rewards,
    died,
    ate,
):
    """Advance the board one tick. Mutates the state arrays; returns the new food count.

    ``rewards``, ``died`` and ``ate`` are caller-allocated outputs, overwritten each call.
    ``ate[p]`` is what pays ``food_reward``. It is not "got longer": at ``max_length`` a snake
    eats without growing. ``max_length == 0`` means no cap. ``food_reward`` and
    ``death_reward`` are the game's scoring, a parameter of the game like its board size.
    """
    height = grid.shape[0]
    width = grid.shape[1]
    n = alive.shape[0]
    capacity = bodies.shape[1]

    intent = np.full(n, -1, dtype=np.int64)  # flat cell index; -1 claims no cell, and is fatal
    eats = np.zeros(n, dtype=np.uint8)
    will_grow = np.zeros(n, dtype=np.uint8)
    vacating = np.zeros(n, dtype=np.uint8)
    tail = np.full(n, -1, dtype=np.int64)
    dead_now = np.zeros(n, dtype=np.uint8)

    for p in range(n):
        rewards[p] = 0.0
        died[p] = 0
        ate[p] = 0

    # --- 1. commit directions -----------------------------------------------------------
    # A 180 into one's own neck is fatal. It has to be said here rather than left to the body
    # check in phase 4: at length 2 the neck *is* the tail, which vacates, so the collision rule
    # alone would let that snake flip in place. The reversing snake claims no cell -- its intent
    # stays -1 -- so it eats nothing and takes part in no head-on.
    for p in range(n):
        if alive[p] == 0:
            continue
        d = direction[p]
        a = actions[p]
        if a < N_DIRECTIONS:
            if a == (d + 2) % N_DIRECTIONS and length[p] > 1:
                continue  # a length-1 snake has no neck and may reverse freely
            d = a  # NONE keeps the current heading
        direction[p] = d

        head = bodies[p, head_ptr[p]]
        y = head // width + DY[d]
        x = head % width + DX[d]
        if y >= 0 and y < height and x >= 0 and x < width:
            intent[p] = y * width + x

    # --- 2. growth, from the pre-move grid ----------------------------------------------
    # Depends only on where food lies and on the length cap, never on who dies, so it is settled
    # up front. A snake at the cap still eats; it just does not get longer.
    for p in range(n):
        if alive[p] == 1 and intent[p] >= 0:
            c = intent[p]
            if grid[c // width, c % width] == FOOD:
                eats[p] = 1
                if max_length == 0 or length[p] < max_length:
                    will_grow[p] = 1

    # --- 3. vacating tails ---------------------------------------------------------------
    # Fixed here, before deaths are known: a snake that crashes this tick still advances its
    # tail. Resolving it the other way needs a fixed-point iteration that can oscillate.
    for p in range(n):
        if alive[p] == 1:
            tail[p] = bodies[p, (head_ptr[p] - length[p] + 1) % capacity]
            if will_grow[p] == 0:
                vacating[p] = 1

    # --- 4. deaths, all judged against the pre-move state --------------------------------
    for p in range(n):
        if alive[p] == 0:
            continue
        c = intent[p]
        if c < 0:
            dead_now[p] = 1  # walked off the board, or reversed into its own neck
            continue
        v = grid[c // width, c % width]
        if v == OBSTACLE:
            dead_now[p] = 1
        elif v >= BODY_BASE:
            # A living body cell. Survivable only if it is a tail about to move away --
            # which covers following oneself as well as following an opponent.
            occupant = v - BODY_BASE
            if vacating[occupant] == 0 or tail[occupant] != c:
                dead_now[p] = 1

    # Head-on: two or more snakes claiming the same cell all die.
    for p in range(n):
        if alive[p] == 0 or intent[p] < 0:
            continue
        for q in range(p + 1, n):
            if alive[q] == 0 or intent[q] < 0:
                continue
            if intent[p] == intent[q]:
                dead_now[p] = 1
                dead_now[q] = 1

    # --- 5. apply movement ---------------------------------------------------------------
    # Every vacating tail is cleared before any head is written, so a tail leaving a cell
    # cannot erase the head that just moved into it.
    for p in range(n):
        if vacating[p] == 1:
            c = tail[p]
            grid[c // width, c % width] = EMPTY

    for p in range(n):
        if alive[p] == 0:
            continue
        if dead_now[p] == 1:
            # The head never advances, but the tail already left.
            if vacating[p] == 1:
                length[p] -= 1
            continue
        c = intent[p]
        head_ptr[p] = (head_ptr[p] + 1) % capacity
        bodies[p, head_ptr[p]] = c
        if eats[p] == 1:
            n_food -= 1
            ate[p] = 1
        if will_grow[p] == 1:
            length[p] += 1
        grid[c // width, c % width] = BODY_BASE + p

    # --- 6. turn the dead into obstacles --------------------------------------------------
    for p in range(n):
        if alive[p] == 1 and dead_now[p] == 1:
            alive[p] = 0
            died[p] = 1
            for k in range(length[p]):
                c = bodies[p, (head_ptr[p] - k) % capacity]
                grid[c // width, c % width] = OBSTACLE

    # --- 7. spawn food --------------------------------------------------------------------
    if n_food < max_food and rand_spawn < food_spawn_prob:
        n_empty = 0
        for y in range(height):
            for x in range(width):
                if grid[y, x] == EMPTY:
                    n_empty += 1
        if n_empty > 0:
            k = int(rand_cell * n_empty)
            if k >= n_empty:  # guards rand_cell == 1.0
                k = n_empty - 1
            seen = 0
            placed = False
            for y in range(height):
                if placed:
                    break
                for x in range(width):
                    if grid[y, x] == EMPTY:
                        if seen == k:
                            grid[y, x] = FOOD
                            n_food += 1
                            placed = True
                            break
                        seen += 1

    # --- 8. rewards -----------------------------------------------------------------------
    for p in range(n):
        if ate[p] == 1:
            rewards[p] += food_reward
        if died[p] == 1:
            rewards[p] += death_reward

    return n_food


step_py = _step_impl

try:  # numba is an optional extra; the engine is fully usable without it, just slower.
    from numba import njit

    NUMBA_AVAILABLE = True
    # Compilation is lazy, so this costs nothing at import time.
    step_nb = njit(cache=True)(_step_impl)
except ImportError:  # pragma: no cover - depends on the install
    NUMBA_AVAILABLE = False
    step_nb = None


def get_step(use_numba: bool = True):
    """Return the step implementation to use: the jitted one if it was wanted and numba is
    installed, else the interpreted one. Silently -- the README tells students without a numba
    build to drop the ``fast`` extra, and the game is the same either way."""
    if use_numba and NUMBA_AVAILABLE:
        return step_nb
    return step_py
