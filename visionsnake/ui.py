"""Resizable Pygame game board, vision dashboard, and live trial cues."""

from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import Callable

import cv2
import pygame as pg

from .camera import CameraWorker, Snapshot
from .config import Mode
from .game import Action, Game, GameEvent, State, read_high_score, save_high_score
from .hand import HAND_CHAINS
from .pipeline import Result
from .recording import calibration_json
from .signals import Gesture, Tracking
from .trials import TrialController

SIZE = (1112, 750)
CELL = 22
BOARD = pg.Rect(36, 159, 28 * CELL, 20 * CELL)
PREVIEW = pg.Rect(714, 171, 361, 228)
KEYS = {
    pg.K_LEFT: Gesture.LEFT, pg.K_a: Gesture.LEFT, pg.K_RIGHT: Gesture.RIGHT, pg.K_d: Gesture.RIGHT,
    pg.K_UP: Gesture.UP, pg.K_w: Gesture.UP, pg.K_DOWN: Gesture.DOWN, pg.K_s: Gesture.DOWN,
}
CARDINAL_KEYS = (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS, pg.K_MINUS, pg.K_KP_MINUS)


@dataclass(frozen=True)
class Palette:
    background: str = "#101824"
    panel: str = "#172433"
    pitch: str = "#111c2a"
    grid: str = "#213145"
    border: str = "#3b5168"
    ink: str = "#f3f7ff"
    muted: str = "#b8cee3"
    accent: str = "#83f1d2"
    body: str = "#49a993"
    warm: str = "#ffcc8b"


THEMES = (
    Palette(),
    Palette(background="#08090b", panel="#111318", pitch="#050506", grid="#2c2c34",
            border="#777d89", ink="#ffffff", muted="#e0e6ed", accent="#ffffff",
            body="#aebbd0", warm="#ffeb53"),
)


@dataclass(frozen=True)
class Button:
    rect: pg.Rect
    label: str
    activate: Callable[[], None]
    selected: bool = False
    disabled: bool = False


class Dashboard:
    """Keep presentation, user input, and deterministic updates on the UI thread."""

    def __init__(self, worker: CameraWorker, score_file: Path, seed: int | None = None,
                 trials: TrialController | None = None, demo: bool = False) -> None:
        pg.display.init()
        pg.font.init()
        pg.display.set_caption("VisionSnake — Adaptive Computer Vision Gaming System")
        display = pg.display.Info()
        scale = min(1.0, (display.current_w - 44) / SIZE[0], (display.current_h - 100) / SIZE[1])
        self.screen = pg.display.set_mode(tuple(round(v * max(0.45, scale)) for v in SIZE), pg.RESIZABLE)
        self.surface = pg.Surface(SIZE)
        self.viewport = self.screen.get_rect()
        self.clock = pg.time.Clock()
        self.worker = worker
        self.trials = trials
        self.demo = demo
        self.score_file = score_file
        self.game = Game(seed=seed, best=read_high_score(score_file))
        self.saved = self.game.best
        self.buttons: list[Button] = []
        self.theme = 0
        self.preview: pg.Surface | None = None
        self._preview_result: Result | None = None
        self.observation: Result | None = None
        self.camera = Snapshot("Off", None, (), "")
        self.last_gesture = Gesture.NEUTRAL
        self.last_gesture_at = -float("inf")
        self.last_sequence = 0
        self.frozen: Result | None = None
        self.drag_start: tuple[float, float] | None = None
        self.drag_end: tuple[float, float] | None = None
        self.image_area = PREVIEW.copy()
        self.suppress_vision_until = 0.0
        self.notice = ""
        regular = pg.font.match_font("segoeui,dejavusans,arial")
        bold = pg.font.match_font("segoeui,dejavusans,arial", bold=True)
        self.fonts = {key: pg.font.Font(face, size) for key, face, size in (
            ("title", bold, 44), ("hero", bold, 38), ("number", bold, 28),
            ("heading", bold, 22), ("body", regular, 17), ("button", bold, 15),
            ("small", regular, 15), ("label", bold, 13),
        )}

    @property
    def p(self) -> Palette:
        return THEMES[self.theme]

    @property
    def collecting(self) -> bool:
        return self.trials is not None and self.trials.phase not in ("ready", "done")

    def text(self, label: str, point: tuple[int, int], font: str = "body",
             color: str | None = None, center: bool = False, max_width: int | None = None) -> None:
        face = self.fonts[font]
        if max_width and face.size(label)[0] > max_width:
            while label and face.size(label + "…")[0] > max_width:
                label = label[:-1]
            label += "…"
        glyph = face.render(label, True, color or self.p.ink)
        area = glyph.get_rect(center=point) if center else glyph.get_rect(topleft=point)
        self.surface.blit(glyph, area)

    def panel(self, rect: pg.Rect, color: str | None = None, radius: int = 15) -> None:
        pg.draw.rect(self.surface, color or self.p.panel, rect, border_radius=radius)
        pg.draw.rect(self.surface, self.p.border, rect, width=1, border_radius=radius)

    def button(self, rect: pg.Rect, label: str, action: Callable[[], None],
               *, selected: bool = False, disabled: bool = False) -> None:
        self.buttons.append(Button(rect, label, action, selected, disabled))
        hover = not disabled and rect.collidepoint(self.logical(pg.mouse.get_pos()))
        if selected and not disabled:
            pg.draw.rect(self.surface, self.p.accent, rect, border_radius=7)
        else:
            self.panel(rect, self.p.grid if hover else self.p.pitch, 7)
        color = self.p.pitch if selected and not disabled else self.p.muted if disabled else self.p.ink
        self.text(label, rect.center, "button", color, True, rect.width - 7)

    def logical(self, point: tuple[int, int]) -> tuple[float, float]:
        x, y = point
        return ((x - self.viewport.x) * SIZE[0] / max(1, self.viewport.w),
                (y - self.viewport.y) * SIZE[1] / max(1, self.viewport.h))

    def toggle_camera(self) -> None:
        if self.collecting:
            return
        if self.camera.state in ("Off", "Unavailable"):
            self.notice = ""
            self.worker.start()
        elif self.camera.state != "Stopping":
            self.cancel_calibration()
            self.worker.stop()

    def switch_mode(self, mode: Mode) -> None:
        if self.trials is not None or mode == self.worker.settings.mode:
            return
        self.cancel_calibration()
        self.worker.configure(replace(self.worker.settings, mode=mode))
        self.observation = None
        self.notice = ""

    def adjust(self, amount: float) -> None:
        settings = self.worker.settings
        if self.trials is None and settings.mode != Mode.BASELINE:
            value = round(max(0.5, min(2.0, settings.sensitivity + amount)), 2)
            if value != settings.sensitivity:
                self.worker.configure(replace(settings, sensitivity=value))

    def hand_side(self) -> None:
        if self.trials is not None or self.worker.settings.mode != Mode.HAND:
            return
        values = ("any", "left", "right")
        side = values[(values.index(self.worker.settings.handedness) + 1) % len(values)]
        self.worker.configure(replace(self.worker.settings, handedness=side))

    def toggle_pinch(self) -> None:
        settings = self.worker.settings
        if self.trials is None and settings.mode == Mode.HAND:
            self.worker.configure(replace(settings, pause_gesture=not settings.pause_gesture))

    def toggle_theme(self) -> None:
        self.theme = (self.theme + 1) % len(THEMES)

    def cancel_calibration(self) -> None:
        self.frozen = None
        self.drag_start = self.drag_end = None

    def calibration(self) -> None:
        if self.collecting or self.worker.settings.mode not in (Mode.COLOR, Mode.COLOR_RAW):
            return
        if self.frozen:
            self.cancel_calibration()
        elif self.observation and monotonic() - self.observation.captured_at < 0.75:
            self.frozen = self.observation
            self.notice = ""
            if self.game.state == State.PLAYING:
                self.game.dispatch(GameEvent(Action.PAUSE))
        else:
            self.notice = "Turn on the camera and wait for its preview."

    def apply_roi(self, end: tuple[float, float]) -> None:
        if self.drag_start is None or self.frozen is None:
            return
        area = self.image_area
        x, y = self.drag_start
        right = min(area.right, max(area.left, end[0]))
        bottom = min(area.bottom, max(area.top, end[1]))
        bounds = ((min(x, right) - area.left) / area.width, (min(y, bottom) - area.top) / area.height,
                  abs(x - right) / area.width, abs(y - bottom) / area.height)
        self.submit_calibration(bounds)

    def submit_calibration(self, bounds: tuple[float, float, float, float]) -> None:
        if self.frozen is None:
            return
        self.worker.set_roi(self.frozen.image, bounds)
        self.suppress_vision_until = monotonic() + 0.4
        self.cancel_calibration()

    def begin(self) -> None:
        if self.frozen:
            self.submit_calibration((0.46, 0.445, 0.08, 0.11))
            return
        if self.trials is None:
            self.game.dispatch(GameEvent(Action.PLAY))
        elif self.observation and self.observation.observation.tracked and self.camera.state == "Live":
            self.trials.start(monotonic())
            self.notice = ""
        elif self.trials.phase == "ready":
            self.notice = "Track the object or hand before starting."

    def restart(self) -> None:
        self.cancel_calibration()
        self.suppress_vision_until = monotonic() + 0.25
        self.game.dispatch(GameEvent(Action.RESTART))

    def pause(self) -> None:
        if self.trials is None and self.frozen is None:
            self.game.dispatch(GameEvent(Action.PAUSE))

    def change_difficulty(self) -> None:
        self.game.dispatch(GameEvent(Action.DIFFICULTY))

    def events(self) -> bool:
        key_actions = {
            pg.K_c: self.toggle_camera, pg.K_k: self.calibration, pg.K_h: self.hand_side,
            pg.K_p: self.toggle_pinch, pg.K_t: self.toggle_theme,
            pg.K_0: lambda: self.switch_mode(Mode.BASELINE),
            pg.K_1: lambda: self.switch_mode(Mode.COLOR), pg.K_2: lambda: self.switch_mode(Mode.HAND),
            pg.K_RETURN: self.begin, pg.K_KP_ENTER: self.begin, pg.K_SPACE: self.pause,
        }
        if self.trials is None:
            key_actions.update({pg.K_r: self.restart, pg.K_f: self.change_difficulty})
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return False
            if event.type == pg.KEYDOWN:
                key = event.key
                if key == pg.K_ESCAPE:
                    if self.frozen:
                        self.cancel_calibration()
                    else:
                        return False
                elif key == pg.K_F8 and self.trials:
                    self.trials.mark_reveal(monotonic())
                elif key in key_actions:
                    key_actions[key]()
                elif key in CARDINAL_KEYS:
                    self.adjust(0.1 if key in CARDINAL_KEYS[:3] else -0.1)
                elif key in KEYS and self.trials is None and self.frozen is None:
                    self.game.dispatch(GameEvent(Action.TURN, KEYS[key]))
            if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                point = self.logical(event.pos)
                if self.frozen and self.image_area.collidepoint(point):
                    self.drag_start = self.drag_end = point
                else:
                    for button in reversed(self.buttons):
                        if not button.disabled and button.rect.collidepoint(point):
                            button.activate()
                            break
            if event.type == pg.MOUSEMOTION and self.drag_start:
                self.drag_end = self.logical(event.pos)
            if event.type == pg.MOUSEBUTTONUP and event.button == 1 and self.drag_start:
                self.apply_roi(self.logical(event.pos))
        return True

    def update(self, elapsed: int, now: float) -> None:
        self.camera = self.worker.snapshot()
        result = self.camera.latest
        live = result is not None and now - result.captured_at < 0.75
        self.observation = result if live else None
        if live and result.sequence != self.last_sequence:
            self.last_sequence = result.sequence
            if result.notice and result.notice != self.notice:
                self.notice = result.notice
        for gesture, at in self.camera.commands:
            if not live or now - at > 0.25:
                continue
            self.last_gesture, self.last_gesture_at = gesture, at
            if self.trials is None and self.frozen is None and now >= self.suppress_vision_until:
                self.game.dispatch(GameEvent(Action.PAUSE if gesture == Gesture.PAUSE else Action.TURN, gesture))
        if self.trials:
            self.trials.advance(now)
        else:
            self.game.advance(elapsed)
            if self.game.best > self.saved:
                self.saved = self.game.best
                try:
                    save_high_score(self.score_file, self.saved)
                except OSError:
                    self.notice = "High score is available for this session."

    def header(self) -> None:
        pg.draw.rect(self.surface, self.p.accent, (36, 39, 5, 56), border_radius=2)
        self.text("VisionSnake", (53, 28), "title")
        self.text("Adaptive Computer Vision Gaming System", (55, 79), "body", self.p.muted)
        if self.trials:
            c = self.trials.recorder.conditions
            # Right-align the condition text inside its card.
            face = self.fonts["small"]
            label = f"{c.lighting}  /  {c.distance_cm:g} cm  /  {c.background}"
            width = min(425, face.size(label)[0])
            self.panel(pg.Rect(1069 - width - 23, 51, width + 34, 44))
            self.text(label, (1070 - width - 6, 64), "small", self.p.muted, max_width=width)
        else:
            for x, label, value in ((843, "SCORE", self.game.score), (965, "HIGH SCORE", self.game.best)):
                self.panel(pg.Rect(x, 31, 111, 65), radius=10)
                self.text(label, (x + 12, 39), "label", self.p.muted)
                self.text(str(value), (x + 11, 57), "number", self.p.accent if x == 843 else self.p.ink)

    def draw_board(self) -> None:
        self.panel(pg.Rect(20, 113, 647, 570))
        self.text("Experiment" if self.trials else self.game.state.value, (36, 124), "heading")
        if self.trials:
            progress = f"{min(self.trials.index + 1, len(self.trials.prompts))} / {len(self.trials.prompts)} trials"
            self.text(progress, (520, 133), "small", self.p.muted)
        pg.draw.rect(self.surface, self.p.pitch, BOARD, border_radius=8)
        for y in range(self.game.rows):
            for x in range((y + 1) % 2, self.game.columns, 2):
                pg.draw.rect(self.surface, self.p.grid, (BOARD.x + x * CELL, BOARD.y + y * CELL, CELL, CELL))
        pg.draw.rect(self.surface, self.p.border, BOARD, width=1)
        if not self.trials:
            self.draw_snake()
        if self.trials or self.frozen or self.game.state != State.PLAYING:
            self.draw_dialog()
        if not self.trials:
            self.button(pg.Rect(36, 620, 135, 40), "Pause / resume", self.pause,
                        disabled=self.game.state not in (State.PLAYING, State.PAUSED))
            self.button(pg.Rect(182, 620, 108, 40), "Restart", self.restart)
            self.button(pg.Rect(302, 620, 156, 40), f"Speed  {self.game.preset}", self.change_difficulty)
        self.button(pg.Rect(470, 620, 182, 40), "High contrast" if not self.theme else "Default theme",
                    self.toggle_theme)

    def draw_snake(self) -> None:
        if self.game.food:
            x, y = self.game.food
            px, py = BOARD.x + x * CELL + CELL // 2, BOARD.y + y * CELL + CELL // 2
            pg.draw.polygon(self.surface, self.p.warm,
                            ((px - 8, py), (px, py - 8), (px + 8, py), (px, py + 8)))
        for index, (x, y) in enumerate(self.game.body):
            rect = pg.Rect(BOARD.x + x * CELL + 2, BOARD.y + y * CELL + 2, CELL - 4, CELL - 4)
            pg.draw.rect(self.surface, self.p.accent if index == 0 else self.p.body, rect, border_radius=5)
            if index == 0:
                dx, dy = self.game.direction
                for side in (-1, 1):
                    point = (rect.centerx + dx * 3 - dy * 4 * side, rect.centery + dy * 3 + dx * 4 * side)
                    pg.draw.circle(self.surface, self.p.pitch, point, 2)

    def draw_dialog(self) -> None:
        if self.frozen:
            title, note, action = "Color calibration", "Drag inside the object, or press Enter to sample the center.", "Cancel"
            callback = self.cancel_calibration
        elif self.trials:
            title, note = self.trials.message()
            action = "Start collection" if self.trials.phase == "ready" else ""
            callback = self.begin
        else:
            title, note, action = {
                State.READY: ("Ready to play", "Use the arrow keys, WASD, or camera gestures.", "Start game"),
                State.PAUSED: ("Paused", "Resume when you are ready to move.", "Resume"),
                State.OVER: ("Game over", f"Score {self.game.score}", "Play again"),
                State.WON: ("Board cleared", f"Score {self.game.score}", "Play again"),
            }[self.game.state]
            callback = self.begin
        area = pg.Rect(108, 283, 471, 184)
        self.panel(area, self.p.pitch)
        self.text(title, (area.centerx, area.y + 47), "hero", self.p.accent, True, area.w - 22)
        self.text(note, (area.centerx, area.y + 89), "body", self.p.muted, True, area.w - 22)
        if action:
            self.button(pg.Rect(area.centerx - 92, area.y + 119, 184, 41), action, callback, selected=True)

    def draw_preview(self) -> None:
        pg.draw.rect(self.surface, self.p.pitch, PREVIEW, border_radius=8)
        result = self.frozen or self.observation
        if result is None:
            state = self.camera.state if self.camera.state != "Live" else "Waiting for camera"
            self.text(state, PREVIEW.center, "heading", self.p.muted, True)
            return
        if result is not self._preview_result:
            self._preview_result = result
            h, w = result.image.shape[:2]
            ratio = min(PREVIEW.width / w, PREVIEW.height / h)
            rgb = cv2.cvtColor(result.image, cv2.COLOR_BGR2RGB)
            image = pg.image.frombuffer(rgb, (w, h), "RGB")
            self.preview = pg.transform.smoothscale(image, (max(1, round(w * ratio)), max(1, round(h * ratio))))
        assert self.preview is not None
        area = self.preview.get_rect(center=PREVIEW.center)
        self.image_area = area
        self.surface.blit(self.preview, area)
        observation = result.observation

        def pixel(x: float, y: float) -> tuple[int, int]:
            return round(area.x + x * area.w), round(area.y + y * area.h)

        self.surface.set_clip(area)
        if self.frozen:
            if self.drag_start and self.drag_end:
                x0, y0 = self.drag_start
                x1, y1 = self.drag_end
                selection = pg.Rect(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
                pg.draw.rect(self.surface, self.p.accent, selection, width=2)
            else:
                rect = pg.Rect(pixel(0.46, 0.445), (round(area.w * 0.08), round(area.h * 0.11)))
                pg.draw.rect(self.surface, self.p.accent, rect, width=2)
        else:
            if observation.bounds:
                x, y, width, height = observation.bounds
                marker = pg.Rect(pixel(x, y), (max(1, round(width * area.w)), max(1, round(height * area.h))))
                pg.draw.rect(self.surface, self.p.accent, marker, width=2)
            if observation.landmarks:
                points = [pixel(x, y) for x, y, _ in observation.landmarks]
                for chain in HAND_CHAINS:
                    pg.draw.lines(self.surface, self.p.accent, False, [points[i] for i in chain], 2)
                for point in points:
                    pg.draw.circle(self.surface, self.p.warm, point, 2)
            if observation.position:
                pg.draw.circle(self.surface, self.p.accent, pixel(*observation.position), 4)
        self.surface.set_clip(None)

    def draw_vision(self, now: float) -> None:
        self.panel(pg.Rect(695, 113, 397, 570))
        self.text("Vision control", (714, 125), "heading")
        camera_label = {"Off": "Camera on", "Unavailable": "Retry camera", "Stopping": "Stopping…"}.get(
            self.camera.state, "Camera off")
        self.button(pg.Rect(957, 122, 118, 34), camera_label, self.toggle_camera, disabled=self.collecting)
        self.draw_preview()
        obs = self.observation.observation if self.observation else None
        status = {
            Tracking.TRACKED: "Tracking active",
            Tracking.LOST: "Tracking lost",
            Tracking.ACQUIRING: "Finding target",
            Tracking.UNCALIBRATED: "Calibration needed",
        }.get(obs.status if obs else None, self.camera.state)
        if self.camera.state == "Live" and obs is None:
            status = "Waiting for frames"
        if obs and obs.hand:
            status = f"{status} · {obs.hand.title()} hand"
        color = self.p.accent if obs and obs.tracked else self.p.warm
        self.text(status, (714, 412), "button", color, max_width=225)
        g = self.last_gesture if self.observation and now - self.last_gesture_at < 0.65 else Gesture.NEUTRAL
        self.text(f"Gesture  {g.value.title()}", (944, 412), "button", self.p.ink, max_width=132)
        conf = obs.confidence if obs else 0
        self.text(f"Confidence  {conf:.0%}" if obs else "Confidence  —", (714, 440), "small", self.p.muted)
        bar = pg.Rect(847, 446, 228, 7)
        pg.draw.rect(self.surface, self.p.grid, bar, border_radius=3)
        if conf > 0:
            pg.draw.rect(self.surface, color, (bar.x, bar.y, round(bar.w * conf), bar.h), border_radius=3)
        result = self.observation
        speed = f"{result.fps:.1f} vision fps   ·   {result.processing_ms:.1f} ms processing" if result else "— vision fps   ·   — ms processing"
        self.text(speed, (714, 465), "small", self.p.muted)
        mode = self.worker.settings.mode
        if self.trials:
            self.text(f"Mode {mode.value} · {mode.label}", (714, 503), "button", self.p.ink)
        else:
            self.button(pg.Rect(714, 495, 174, 36), "1  Adaptive color",
                        lambda: self.switch_mode(Mode.COLOR), selected=mode in (Mode.COLOR, Mode.COLOR_RAW))
            self.button(pg.Rect(900, 495, 175, 36), "2  Markerless hand",
                        lambda: self.switch_mode(Mode.HAND), selected=mode == Mode.HAND)
        if mode == Mode.BASELINE and self.trials is None:
            self.text("Fixed green marker · historical baseline", (714, 551), "button")
        elif mode in (Mode.COLOR, Mode.COLOR_RAW):
            label = "Cancel selection" if self.frozen else "Calibrate color"
            self.button(pg.Rect(714, 542, 170, 38), label, self.calibration, disabled=self.collecting)
        elif mode == Mode.HAND:
            self.button(pg.Rect(714, 542, 170, 38), f"Hand  {self.worker.settings.handedness.title()}",
                        self.hand_side, disabled=self.trials is not None)
        if mode != Mode.BASELINE:
            disabled = self.trials is not None
            self.button(pg.Rect(914, 542, 40, 38), "−", lambda: self.adjust(-0.1), disabled=disabled)
            self.text(f"{self.worker.settings.sensitivity:.2f}×", (994, 561), "button", center=True)
            self.button(pg.Rect(1035, 542, 40, 38), "+", lambda: self.adjust(0.1), disabled=disabled)
            self.text("Sensitivity", (961, 592), "small", self.p.muted)
        if mode == Mode.HAND:
            label = "Pinch pause on" if self.worker.settings.pause_gesture else "Pinch pause off"
            self.button(pg.Rect(714, 588, 170, 32), label, self.toggle_pinch, disabled=self.trials is not None)
        detail = self.camera.failure or self.notice
        if not detail and self.frozen:
            detail = "Choose one solid, saturated patch."
        elif not detail and obs and obs.status == Tracking.UNCALIBRATED:
            detail = "Show a colored object, then press K to calibrate."
        elif not detail and obs and obs.status == Tracking.LOST:
            detail = ("Show a green marker in the preview." if mode == Mode.BASELINE else
                      "Bring your object or hand back into view.")
        if detail:
            self.text(detail, (714, 641), "small", self.p.warm, max_width=361)

    def draw(self, now: float) -> None:
        self.surface.fill(self.p.background)
        self.buttons.clear()
        self.header()
        self.draw_board()
        self.draw_vision(now)
        if self.trials:
            hints = "Enter start  ·  F8 mark reveal  ·  K calibrate color  ·  T theme  ·  Esc exit"
        else:
            hints = "Arrows / WASD steer  ·  Space pause  ·  R restart  ·  C camera  ·  0 fixed green  ·  K calibrate  ·  T theme"
            if self.demo:
                hints += "  ·  Synthetic demo"
        self.text(hints, (36, 704), "small", self.p.muted, max_width=900)
        self.text(f"{self.clock.get_fps():.0f} render fps", (982, 704), "small", self.p.muted)
        sw, sh = self.screen.get_size()
        factor = min(sw / SIZE[0], sh / SIZE[1])
        size = (max(1, round(SIZE[0] * factor)), max(1, round(SIZE[1] * factor)))
        self.viewport = pg.Rect((0, 0), size)
        self.viewport.center = self.screen.get_rect().center
        self.screen.fill(self.p.background)
        image = self.surface if size == SIZE else pg.transform.smoothscale(self.surface, size)
        self.screen.blit(image, self.viewport)
        pg.display.flip()

    def run(self, enable_camera: bool = True, frame_limit: int | None = None) -> None:
        frames = 0
        try:
            if enable_camera:
                self.worker.start()
            while frame_limit is None or frames < frame_limit:
                elapsed = self.clock.tick(60)
                if not self.events():
                    break
                now = monotonic()
                self.update(elapsed, now)
                self.draw(now)
                if self.trials:
                    self.trials.presented(monotonic(), calibration_json(self.observation))
                frames += 1
        finally:
            if self.trials:
                self.trials.interrupt(monotonic())
            self.worker.close()
            pg.quit()
