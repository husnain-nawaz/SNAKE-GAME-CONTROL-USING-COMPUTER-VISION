"""Snake with a Pygame interface and integrated webcam controls."""

from collections import deque
from pathlib import Path
import random
import sys
from time import monotonic

import pygame

from arcade_camera import Camera, MarkerMotion


SIZE = (1120, 744)
COLS, ROWS, CELL = 32, 24, 20
BOARD = pygame.Rect(54, 174, COLS * CELL, ROWS * CELL)
PREVIEW = pygame.Rect(752, 174, 316, 214)
CAMERA_BUTTON = pygame.Rect(752, 426, 316, 36)
PLAY_BUTTON = pygame.Rect(265, 468, 218, 44)
PAUSE_BUTTON = pygame.Rect(616, 131, 78, 30)

INK = (233, 244, 245)
MUTED = (154, 180, 185)
DIM = (114, 145, 151)
PANEL = (16, 32, 42)
BORDER = (39, 62, 72)
GRID = (11, 26, 32)
GREEN = (157, 240, 175)
GOLD = (245, 184, 100)
DEEP = (7, 20, 24)

KEYS = {
    pygame.K_LEFT: (-1, 0), pygame.K_a: (-1, 0),
    pygame.K_RIGHT: (1, 0), pygame.K_d: (1, 0),
    pygame.K_UP: (0, -1), pygame.K_w: (0, -1),
    pygame.K_DOWN: (0, 1), pygame.K_s: (0, 1),
}

CAMERA_LABELS = {
    "off": ("Off", DIM),
    "stopping": ("Stopping", GOLD),
    "starting": ("Starting", GOLD),
    "waiting": ("Waiting", GOLD),
    "live": ("Live", GREEN),
    "unavailable": ("Unavailable", GOLD),
}


class Game:
    def __init__(self, eat_sound=None):
        self.best = 0
        self.eat_sound = eat_sound
        self.start()
        self.state = "ready"

    def start(self):
        self.score = 0
        self.snake = deque([(9, 12), (8, 12), (7, 12)])
        self.direction = (1, 0)
        self.next_direction = self.direction
        self.elapsed = 0
        self.food = self.find_food()
        self.state = "playing"

    def find_food(self):
        occupied = set(self.snake)
        free = [(x, y) for y in range(ROWS) for x in range(COLS) if (x, y) not in occupied]
        return random.choice(free) if free else None

    def turn(self, direction):
        if self.state != "playing" or direction is None:
            return
        if direction != (-self.direction[0], -self.direction[1]):
            self.next_direction = direction

    def toggle_pause(self):
        if self.state == "playing":
            self.state = "paused"
        elif self.state == "paused":
            self.state = "playing"

    def play(self):
        if self.state == "paused":
            self.toggle_pause()
        elif self.state != "playing":
            self.start()

    def update(self, milliseconds):
        if self.state != "playing":
            return
        self.elapsed += min(milliseconds, 100)
        interval = max(85, 187 - self.score // 2)
        if self.elapsed < interval:
            return
        self.elapsed -= interval
        self.direction = self.next_direction
        x, y = self.snake[0]
        head = (x + self.direction[0], y + self.direction[1])
        eating = head == self.food
        hits_body = head in self.snake and (eating or head != self.snake[-1])
        if hits_body or not (0 <= head[0] < COLS and 0 <= head[1] < ROWS):
            self.state = "over"
            return

        self.snake.appendleft(head)
        if not eating:
            self.snake.pop()
            return
        self.score += 10
        self.best = max(self.score, self.best)
        if self.eat_sound is not None:
            self.eat_sound.play()
        self.food = self.find_food()
        if self.food is None:
            self.state = "won"


def rounded(surface, rect, color, radius=12):
    x, y, width, height = rect
    pygame.draw.rect(surface, color, (x + radius, y, width - 2 * radius, height))
    pygame.draw.rect(surface, color, (x, y + radius, width, height - 2 * radius))
    for cx in (x + radius, x + width - radius - 1):
        for cy in (y + radius, y + height - radius - 1):
            pygame.draw.circle(surface, color, (cx, cy), radius)


def card(surface, rect, fill=PANEL, outline=BORDER, radius=13):
    rect = pygame.Rect(rect)
    rounded(surface, rect, outline, radius)
    rounded(surface, rect.inflate(-2, -2), fill, radius - 1)


def load_sound():
    try:
        pygame.mixer.init()
        return pygame.mixer.Sound(str(Path(__file__).resolve().parent / "sounds" / "appleEatSound.wav"))
    except (OSError, pygame.error):
        return None


class Arcade:
    def __init__(self, camera):
        pygame.display.init()
        pygame.font.init()
        self.camera = camera
        self.motion = MarkerMotion()
        self.game = Game(load_sound())
        self.clock = pygame.time.Clock()
        display = pygame.display.Info()
        scale = min(1, (display.current_w - 44) / SIZE[0], (display.current_h - 100) / SIZE[1])
        scale = max(0.45, scale)
        self.screen = pygame.display.set_mode(tuple(round(d * scale) for d in SIZE), pygame.RESIZABLE)
        self.canvas = pygame.Surface(SIZE, depth=32)
        self.background = self.build_background()
        self.grid = self.build_grid()
        self.shade = pygame.Surface(BOARD.size, pygame.SRCALPHA, 32)
        self.shade.fill((5, 14, 19, 186))
        regular = pygame.font.match_font("segoeui,dejavusans,arial")
        bold = pygame.font.match_font("segoeui,dejavusans,arial", bold=True)
        self.fonts = {
            "hero": pygame.font.Font(bold, 44),
            "title": pygame.font.Font(bold, 39),
            "score": pygame.font.Font(bold, 28),
            "section": pygame.font.Font(bold, 18),
            "button": pygame.font.Font(bold, 16),
            "body": pygame.font.Font(regular, 16),
            "small": pygame.font.Font(regular, 13),
            "label": pygame.font.Font(bold, 12),
        }
        self.viewport = pygame.Rect((0, 0), self.screen.get_size())
        self.preview_surface = None
        self.observation = None
        self.signal = None
        self.signal_at = 0
        self.camera_state = None

    @staticmethod
    def build_background():
        background = pygame.Surface(SIZE, depth=32)
        for y in range(SIZE[1]):
            fraction = y / SIZE[1]
            color = (round(13 - 4 * fraction), round(28 - 12 * fraction), round(36 - 11 * fraction))
            pygame.draw.line(background, color, (0, y), (SIZE[0], y))
        return background

    @staticmethod
    def build_grid():
        grid = pygame.Surface(BOARD.size, depth=32)
        grid.fill(GRID)
        for y in range(ROWS):
            for x in range(COLS):
                if (x + y) % 2 == 0:
                    pygame.draw.rect(grid, (13, 29, 35), (x * CELL, y * CELL, CELL, CELL))
        for x in range(0, BOARD.width, CELL * 4):
            pygame.draw.line(grid, (23, 42, 47), (x, 0), (x, BOARD.height))
        for y in range(0, BOARD.height, CELL * 4):
            pygame.draw.line(grid, (23, 42, 47), (0, y), (BOARD.width, y))
        return grid

    def text(self, value, pos, font="body", color=INK, centered=False):
        rendered = self.fonts[font].render(value, True, color)
        box = rendered.get_rect(center=pos) if centered else rendered.get_rect(topleft=pos)
        self.canvas.blit(rendered, box)

    def button(self, rect, label, primary=False, disabled=False):
        hover = rect.collidepoint(self.logical_mouse()) and not disabled
        fill = (183, 255, 195) if hover else GREEN
        if primary:
            rounded(self.canvas, rect, fill, 9)
        else:
            card(self.canvas, rect, (36, 65, 75) if hover else (22, 44, 54), radius=8)
        self.text(label, rect.center, "button", DEEP if primary else DIM if disabled else INK, True)

    def logical_mouse(self):
        x, y = pygame.mouse.get_pos()
        return self.logical_point((x, y))

    def logical_point(self, pos):
        return ((pos[0] - self.viewport.x) * SIZE[0] / self.viewport.width,
                (pos[1] - self.viewport.y) * SIZE[1] / self.viewport.height)

    def events(self, now):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.set_mode(
                    (max(560, event.w), max(372, event.h)), pygame.RESIZABLE)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in KEYS:
                    self.game.turn(KEYS[event.key])
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self.game.play()
                elif event.key == pygame.K_SPACE:
                    self.game.toggle_pause()
                elif event.key == pygame.K_c:
                    self.toggle_camera(now)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                point = self.logical_point(event.pos)
                if CAMERA_BUTTON.collidepoint(point):
                    self.toggle_camera(now)
                elif self.game.state != "playing" and PLAY_BUTTON.collidepoint(point):
                    self.game.play()
                elif self.game.state in ("playing", "paused") and PAUSE_BUTTON.collidepoint(point):
                    self.game.toggle_pause()
        return True

    def toggle_camera(self, now):
        state = self.camera.state(now)
        if state in ("off", "unavailable"):
            self.camera.start()
        elif state != "stopping":
            self.camera.stop()

    def update_camera(self, now):
        state = self.camera.state(now)
        if state != self.camera_state:
            self.camera_state = state
            pygame.display.set_caption("Snake Arcade | Camera " + CAMERA_LABELS[state][0].lower())
        observation = self.camera.latest if state == "live" else None
        if state != "live":
            self.observation = self.preview_surface = self.signal = None
            self.motion.update(None, now)
            return
        if observation is self.observation:
            return
        self.observation = observation
        height, width = observation.rgb.shape[:2]
        frame = pygame.image.frombuffer(observation.rgb.tobytes(), (width, height), "RGB")
        ratio = min(PREVIEW.width / width, PREVIEW.height / height)
        self.preview_surface = pygame.transform.smoothscale(frame, (round(width * ratio), round(height * ratio)))
        direction = self.motion.update(observation.center, observation.time)
        if direction:
            self.signal, self.signal_at = direction, now
            self.game.turn(direction)

    def header(self):
        rounded(self.canvas, (36, 31, 49, 49), (28, 58, 57), 12)
        for x, y in ((47, 57), (56, 57), (65, 57), (65, 48)):
            rounded(self.canvas, (x, y, 8, 8), GREEN, 2)
        self.text("Snake Arcade", (100, 20), "title")
        self.text("Keyboard & webcam controls", (102, 69), "small", MUTED)

        for x, label, value in ((852, "SCORE", self.game.score), (972, "BEST", self.game.best)):
            card(self.canvas, (x, 30, 112, 60), (17, 36, 44), radius=10)
            self.text(label, (x + 13, 37), "label", MUTED)
            self.text(str(value), (x + 12, 51), "score", GREEN if label == "SCORE" else INK)
        pygame.draw.line(self.canvas, BORDER, (36, 104), (1084, 104))

    def draw_board(self):
        card(self.canvas, (36, 120, 676, 562))
        labels = {"ready": "Ready", "playing": "In play", "paused": "Paused", "over": "Game over", "won": "Board cleared"}
        active = self.game.state == "playing"
        pygame.draw.circle(self.canvas, GREEN if active else GOLD, (61, 147), 4)
        self.text(labels[self.game.state], (74, 137), "button")
        if self.game.state in ("playing", "paused"):
            self.button(PAUSE_BUTTON, "Pause" if active else "Resume")

        pygame.draw.rect(self.canvas, BORDER, BOARD.inflate(2, 2))
        self.canvas.blit(self.grid, BOARD.topleft)
        if self.game.food is not None:
            x, y = self.game.food
            center = (BOARD.x + x * CELL + CELL // 2, BOARD.y + y * CELL + CELL // 2)
            pygame.draw.circle(self.canvas, (63, 52, 38), center, 9)
            pygame.draw.circle(self.canvas, GOLD, center, 6)
            pygame.draw.circle(self.canvas, (255, 220, 154), (center[0] - 2, center[1] - 2), 2)
        for index, (x, y) in enumerate(self.game.snake):
            rect = pygame.Rect(BOARD.x + x * CELL + 1, BOARD.y + y * CELL + 1, CELL - 2, CELL - 2)
            color = GREEN if index == 0 else (66, max(113, 201 - index * 5), max(107, 153 - index * 2))
            rounded(self.canvas, rect, color, 5)
            if index == 0:
                dx, dy = self.game.direction
                for side in (-1, 1):
                    eye = (rect.centerx + dx * 4 - dy * 4 * side, rect.centery + dy * 4 + dx * 4 * side)
                    pygame.draw.circle(self.canvas, DEEP, eye, 2)
        if not active:
            self.overlay()

    def overlay(self):
        self.canvas.blit(self.shade, BOARD.topleft)
        card(self.canvas, (162, 286, 424, 254), (17, 34, 42), (56, 86, 89), 16)
        state = self.game.state
        if state == "ready":
            title, detail, action = "Ready to play?", "Use arrow keys or move a green marker.", "Start game"
        elif state == "paused":
            title, detail, action = "Paused", "Your round is ready when you are.", "Resume game"
        else:
            title = "Board cleared!" if state == "won" else "Game over"
            detail = "Score {}    Best {}".format(self.game.score, self.game.best)
            action = "Play again"
        pygame.draw.circle(self.canvas, (32, 62, 59), (374, 326), 17)
        if state == "paused":
            pygame.draw.line(self.canvas, GREEN, (370, 320), (370, 332), 3)
            pygame.draw.line(self.canvas, GREEN, (378, 320), (378, 332), 3)
        else:
            pygame.draw.polygon(self.canvas, GREEN, ((370, 318), (370, 334), (382, 326)))
        self.text(title, (374, 383), "hero", INK, True)
        self.text(detail, (374, 431), "body", MUTED, True)
        self.button(PLAY_BUTTON, action, primary=True)
        self.text("Enter", (374, 523), "small", DIM, True)

    def draw_camera(self, now):
        card(self.canvas, (736, 120, 348, 359))
        self.text("Camera control", (752, 137), "section")
        label, accent = CAMERA_LABELS[self.camera_state]
        badge = pygame.Rect(964, 133, 104, 25)
        rounded(self.canvas, badge, (27, 51, 56), 9)
        self.text(label, badge.center, "label", accent, True)
        pygame.draw.rect(self.canvas, (6, 16, 21), PREVIEW)
        preview, observation = self.preview_surface, self.observation
        if preview is not None:
            image_area = preview.get_rect(center=PREVIEW.center)
            self.canvas.blit(preview, image_area)
            if observation.bounds is not None:
                x, y, width, height = observation.bounds
                marker = pygame.Rect(image_area.x + round(x * image_area.w), image_area.y + round(y * image_area.h),
                                     round(width * image_area.w), round(height * image_area.h))
                pygame.draw.rect(self.canvas, GREEN, marker, 2)
                pygame.draw.circle(self.canvas, GREEN, marker.center, 3)
        else:
            x, y = PREVIEW.center
            pygame.draw.circle(self.canvas, (21, 42, 49), (x, y - 18), 32)
            pygame.draw.rect(self.canvas, MUTED, (x - 15, y - 27, 29, 18), 2)
            pygame.draw.circle(self.canvas, MUTED, (x - 1, y - 18), 4, 1)
            pygame.draw.line(self.canvas, MUTED, (x - 7, y - 29), (x + 4, y - 29), 2)
            message = {
                "off": "Camera off",
                "stopping": "Closing camera",
                "starting": "Opening camera",
                "waiting": "Waiting for camera frames",
                "unavailable": "Camera unavailable",
            }.get(self.camera_state, "Reading camera")
            self.text(message, (x, y + 33), "button", MUTED, True)

        if self.camera_state == "live":
            dot = GREEN if observation and observation.center else GOLD
            detail = "Marker detected" if observation and observation.center else "Show a green object"
        else:
            dot = accent
            detail = "Keyboard controls are available"
            if self.camera.failure and self.camera_state == "unavailable":
                detail = "Close other camera apps, then retry"
        pygame.draw.circle(self.canvas, dot, (757, 407), 4)
        self.text(detail, (769, 398), "small", MUTED)

        if self.signal is not None and now - self.signal_at < 0.7 and self.camera_state == "live":
            direction = {(-1, 0): "LEFT", (1, 0): "RIGHT", (0, -1): "UP", (0, 1): "DOWN"}[self.signal]
            self.text(direction, (1055, 407), "label", GREEN, True)
        buttons = {"off": "Turn camera on", "stopping": "Closing camera", "unavailable": "Retry camera"}
        self.button(CAMERA_BUTTON, buttons.get(self.camera_state, "Turn camera off"),
                    disabled=self.camera_state == "stopping")

    def controls(self):
        card(self.canvas, (736, 495, 348, 187))
        self.text("Controls", (752, 510), "section")
        for y, action, key in ((547, "Move", "Arrows / WASD"), (588, "Pause or resume", "Space"), (629, "Toggle camera", "C")):
            if y != 547:
                pygame.draw.line(self.canvas, BORDER, (752, y - 7), (1068, y - 7))
            self.text(action, (752, y + 3), "body", MUTED)
            card(self.canvas, (935, y, 133, 26), (20, 39, 49), radius=7)
            self.text(key, (1001, y + 13), "small", INK, True)

    def draw(self, now):
        self.canvas.blit(self.background, (0, 0))
        self.header()
        self.draw_board()
        self.draw_camera(now)
        self.controls()
        self.text("Esc to quit", (36, 702), "small", DIM)
        width, height = self.screen.get_size()
        scale = min(width / SIZE[0], height / SIZE[1])
        size = (round(SIZE[0] * scale), round(SIZE[1] * scale))
        self.viewport = pygame.Rect((0, 0), size)
        self.viewport.center = self.screen.get_rect().center
        self.screen.fill((7, 15, 21))
        surface = self.canvas if size == SIZE else pygame.transform.smoothscale(self.canvas, size)
        self.screen.blit(surface, self.viewport)
        pygame.display.flip()

    def run(self):
        self.camera.start()
        try:
            while True:
                elapsed = self.clock.tick(60)
                now = monotonic()
                if not self.events(now):
                    break
                self.update_camera(now)
                self.game.update(elapsed)
                self.draw(now)
        finally:
            self.camera.close()
            pygame.quit()


if __name__ == "__main__":
    Arcade(Camera()).run()
