"""A pygame window: the ``Renderer`` and the ``InputSource`` for human play.

One object implements both protocols because pygame's display and its event queue are the same
global. Splitting them would mean inventing a handshake between two halves of one window for no
gain -- and the seam that actually matters is already drawn: the runner talks to protocols, so it
never imports this module, and neither does ``snake.runner``.

This is the only file in the project allowed to import pygame.
"""

import numpy as np

from ..control.actions import TURN_LEFT, TURN_RIGHT
from ..core.constants import BODY_BASE, DOWN, EMPTY, FOOD, OBSTACLE, RIGHT, UP
from .protocols import Intent

try:
    import pygame
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by hand, not in CI
    raise ModuleNotFoundError(
        "the play window needs pygame, a dependency of this project that is missing from the "
        "environment.\n  reinstall with:  uv sync --extra fast --extra deep"
    ) from exc


# A key is a turn, relative to the way the snake is heading -- the two actions an agent has
# beside going forward, which is what pressing nothing does. A person at the window so plays
# with exactly the env's actions; there is no key for a direction on the screen.
KEY_ACTIONS = {
    pygame.K_LEFT: TURN_LEFT,
    pygame.K_a: TURN_LEFT,
    pygame.K_RIGHT: TURN_RIGHT,
    pygame.K_d: TURN_RIGHT,
}
KEY_QUIT = (pygame.K_q, pygame.K_ESCAPE)
KEY_RESTART = (pygame.K_r,)

BACKGROUND = (18, 20, 26)
GRID_LINE = (30, 33, 42)
PANEL = (13, 14, 19)
TEXT = (222, 226, 236)
TEXT_DIM = (128, 134, 150)
FOOD_COLOR = (236, 96, 90)
CORPSE = (58, 62, 74)
YOU_OUTLINE = (245, 248, 255)  # rings your own snake, so "which one am I" never depends on hue

# Seat 0 -- the human -- gets the one colour that reads as "you"; the rest are distinguishable
# from it and from each other. (body, head)
SEAT_COLORS = (
    ((86, 190, 122), (140, 230, 168)),  # green
    ((84, 148, 226), (140, 190, 245)),  # blue
    ((214, 160, 74), (240, 198, 124)),  # amber
    ((178, 122, 214), (212, 170, 240)),  # violet
)
PLAYER_CHARS = "abcd"


class PygameWindow:
    """A window onto one round, and the keyboard driving one seat of it.

    ``seat`` is the highlighted one -- ringed on the board, first in the HUD, the subject of the
    game-over card. That is the logging-and-rendering use ``SeatInfo.seat`` sanctions --
    nothing here feeds a policy.

    ``steer=False`` makes it a window that only watches: it claims no seat, so the runner's
    roster check accepts a bot in ``seat``, and ``poll`` still answers quit and restart but
    lets turn keys fall through -- a bot would ignore them anyway, and a relay in another
    seat must not receive keys meant for nobody.
    """

    def __init__(
        self, game, seat: int = 0, cell: int = 24, title: str = "snake", *, steer: bool = True
    ):
        board = game.board
        if not 0 <= seat < board.n_players:
            raise ValueError(f"seat {seat} is out of range for {board.n_players} players")

        self.game = game
        self.seat = int(seat)
        self.steer = bool(steer)
        # The InputSource contract: which seats this drives. A watching window drives none.
        self.seats = (int(seat),) if self.steer else ()
        self.cell = int(cell)
        self._board_size = (board.width * self.cell, board.height * self.cell)
        # Text is sized by the window, not the cell. The cell is chosen to fill a window
        # whatever the board (scripts/play.py: 26 px on 20x20, 130 px on 4x4), so a font that
        # followed it would be five times larger on the small board for the same window.
        self._unit = max(12, min(self._board_size) // 30)
        self._hud_height = 9 * self._unit // 4

        # Only the two subsystems this needs. A bare pygame.init() also brings up the mixer,
        # which on a machine with no sound card -- WSL, a CI runner -- prints a screenful of
        # ALSA errors before drawing anything, and the game has no audio to lose.
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode(
            (self._board_size[0], self._board_size[1] + self._hud_height)
        )
        self._font = pygame.font.SysFont("monospace", self._unit)
        self._big_font = pygame.font.SysFont("monospace", 9 * self._unit // 4, bold=True)

        self._quit = False
        self._restart = False

    # --- InputSource ---------------------------------------------------------------------

    def poll(self) -> Intent:
        """Drain the event queue: steering goes into the seat, quit/restart go to the runner.

        A turn key is latched the moment it is seen. The relay keeps one action and a later
        write replaces it, so only the *last* key before a tick counts: pressing two keys between
        ticks is the player changing their mind, not queuing two moves -- and a queue would make
        the snake keep turning after the player stopped pressing.

        Left and right are turns from the snake's own heading, not directions on the screen:
        with the snake heading down the screen, the left key takes it to the screen's right.
        That is the env's action space at the keyboard. Any other key does nothing, and a tick
        without a key goes forward.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._quit = True
            elif event.type == pygame.KEYDOWN:
                if event.key in KEY_QUIT:
                    self._quit = True
                elif event.key in KEY_RESTART:
                    self._restart = True
                elif self.steer and event.key in KEY_ACTIONS:
                    self.game.controls[self.seat].set_action(KEY_ACTIONS[event.key])

        intent = Intent(quit=self._quit, restart=self._restart)
        self._restart = False
        return intent

    def pump(self) -> None:
        """Drain the event queue without reading anything out of it.

        For a viewer that renders but does not steer -- the Gymnasium env, whose only relay is
        the agent's own. ``poll`` would latch a stray arrow key straight into that seat and
        overwrite the policy's action; SDL still has to be serviced, though, or the OS marks the
        window unresponsive after a few seconds.
        """
        pygame.event.pump()

    # --- Renderer ------------------------------------------------------------------------

    def draw(self, game, result=None) -> None:
        self._draw_board(game.board)
        self._draw_hud(game.board)
        pygame.display.flip()

    def draw_game_over(self, game, summary) -> None:
        self._draw_board(game.board)
        self._draw_hud(game.board)
        self._draw_overlay(summary)
        pygame.display.flip()

    def close(self) -> None:
        pygame.quit()

    # --- painting ------------------------------------------------------------------------

    def _draw_board(self, board) -> None:
        cell, state = self.cell, board.state
        self.screen.fill(BACKGROUND)

        for x in range(1, board.width):
            pygame.draw.line(self.screen, GRID_LINE, (x * cell, 0), (x * cell, self._board_size[1]))
        for y in range(1, board.height):
            pygame.draw.line(self.screen, GRID_LINE, (0, y * cell), (self._board_size[0], y * cell))

        heads = {state.head_cell(p): p for p in range(board.n_players) if state.alive[p] == 1}
        inset = max(1, cell // 12)
        ring = max(2, cell // 8)  # thin enough to be a ring, thick enough to see at cell=20
        grid = np.asarray(state.grid)
        for y in range(board.height):
            row = grid[y]
            for x in range(board.width):
                v = int(row[x])
                if v == EMPTY:
                    continue
                rect = pygame.Rect(x * cell, y * cell, cell, cell)
                if v == FOOD:
                    pygame.draw.circle(self.screen, FOOD_COLOR, rect.center, cell // 3)
                elif v == OBSTACLE:  # a corpse: permanent, and just as lethal
                    pygame.draw.rect(self.screen, CORPSE, rect.inflate(-2 * inset, -2 * inset))
                else:
                    p = v - BODY_BASE
                    body, head = SEAT_COLORS[p % len(SEAT_COLORS)]
                    is_head = heads.get(y * board.width + x) == p
                    shape = rect.inflate(-2 * inset, -2 * inset)
                    pygame.draw.rect(
                        self.screen,
                        head if is_head else body,
                        shape,
                        border_radius=cell // 4,
                    )
                    # Your own snake is ringed, not just tinted. Colour alone is a poor way to
                    # answer "which one am I" -- there are four of them, one is a corpse-grey
                    # away from another, and some players cannot tell green from amber at all.
                    if p == self.seat:
                        pygame.draw.rect(
                            self.screen, YOU_OUTLINE, shape, width=ring, border_radius=cell // 4
                        )
                    if is_head:
                        self._draw_eyes(rect, int(state.direction[p]))

    def _draw_eyes(self, rect, direction: int) -> None:
        """Two dots on the leading edge -- the one thing that says which end moves."""
        r = max(1, self.cell // 9)
        along, across = self.cell // 4, self.cell // 5
        cx, cy = rect.center
        if direction in (UP, DOWN):
            oy = -along if direction == UP else along
            centres = ((cx - across, cy + oy), (cx + across, cy + oy))
        else:
            ox = along if direction == RIGHT else -along
            centres = ((cx + ox, cy - across), (cx + ox, cy + across))
        for centre in centres:
            pygame.draw.circle(self.screen, BACKGROUND, centre, r)

    def _draw_hud(self, board) -> None:
        """One entry per seat, each in that seat's colour, yours first and ringed like its snake.

        The board says which snake is which by colour; saying it again here in words is what
        makes the colour legible in the first place.
        """
        state = board.state
        top = self._board_size[1]
        pygame.draw.rect(
            self.screen, PANEL, pygame.Rect(0, top, self._board_size[0], self._hud_height)
        )

        tick = self._font.render(f"tick {board.tick_count}", True, TEXT_DIM)
        y = top + (self._hud_height - tick.get_height()) // 2
        x = self._unit // 2
        self.screen.blit(tick, (x, y))
        x += tick.get_width() + self._unit

        swatch = self._font.get_height() * 2 // 3
        seats = [self.seat] + [p for p in range(board.n_players) if p != self.seat]
        for p in seats:
            body, head = SEAT_COLORS[p % len(SEAT_COLORS)]
            mine = p == self.seat
            box = pygame.Rect(x, y + (tick.get_height() - swatch) // 2, swatch, swatch)
            pygame.draw.rect(self.screen, head if mine else body, box, border_radius=swatch // 4)
            if mine:
                pygame.draw.rect(
                    self.screen,
                    YOU_OUTLINE,
                    box,
                    width=max(1, swatch // 8),
                    border_radius=swatch // 4,
                )
            x += swatch + swatch // 2

            dead = state.alive[p] == 0
            name = "YOU" if mine and self.steer else PLAYER_CHARS[p]
            # The score, not the length: on a capped game (solo-4x4) the length never moves.
            label = f"{name} {board.scores[p]:g}" + (" dead" if dead else "")
            colour = TEXT_DIM if dead else (head if mine else body)
            text = self._font.render(label, True, colour)
            self.screen.blit(text, (x, y))
            x += text.get_width() + self._unit

    def _draw_overlay(self, summary) -> None:
        """The board stays visible behind the card -- seeing where you died is half the point."""
        dim = pygame.Surface(self._board_size, pygame.SRCALPHA)
        dim.fill((10, 11, 15, 165))
        self.screen.blit(dim, (0, 0))

        who = "you" if self.steer else PLAYER_CHARS[self.seat]
        survived = f"{who} survived" if summary.alive[self.seat] else f"{who} died"
        score = summary.scores[self.seat]
        eaten = int(summary.food_eaten[self.seat])
        lines = [
            (self._big_font, "GAME OVER", TEXT),
            (self._font, f"{survived} -- {summary.ticks} ticks", TEXT),
            (self._font, f"{who}: score {score:g}   ate {eaten}", TEXT),
            (self._font, "", TEXT),
            (self._font, "r = restart    q = quit", TEXT_DIM),
        ]
        rendered = [font.render(text, True, color) for font, text, color in lines]
        gap = self._unit // 3
        total = sum(s.get_height() for s in rendered) + gap * (len(rendered) - 1)
        pad = self._unit
        # An opaque card, so the text is legible over whatever the snakes left underneath.
        card = pygame.Rect(0, 0, max(s.get_width() for s in rendered) + 4 * pad, total + 2 * pad)
        card.center = (self._board_size[0] // 2, self._board_size[1] // 2)
        pygame.draw.rect(self.screen, PANEL, card, border_radius=pad // 2)
        pygame.draw.rect(self.screen, GRID_LINE, card, width=2, border_radius=pad // 2)

        y = card.top + pad
        for surface in rendered:
            self.screen.blit(surface, ((self._board_size[0] - surface.get_width()) // 2, y))
            y += surface.get_height() + gap


__all__ = ["KEY_ACTIONS", "PygameWindow"]
