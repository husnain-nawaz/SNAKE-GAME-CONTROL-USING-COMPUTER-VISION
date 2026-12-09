"""Marker Snake, an AI-assisted implementation created in December 2026."""

import argparse
import ctypes
from ctypes import wintypes
import sys
from time import monotonic

import cv2
import numpy as np
import pyautogui
import pygame as pg

from game import Board, Heading
from vision import FRAME_SIDE, Webcam


SIZE = (728, 718)
CELL = 20
GRID = pg.Rect(44, 158, Board.columns * CELL, Board.rows * CELL)
ACTION = pg.Rect(GRID.centerx - 85, 439, 170, 45)
CAMERA = pg.Rect(515, 666, 168, 36)

PAGE = (15, 17, 18)
CARD = (21, 23, 24)
EDGE = (54, 59, 57)
TEXT = (244, 246, 243)
MUTED = (173, 181, 175)
PITCH = (4, 6, 5)
LINE = (27, 32, 29)
LEAF = (35, 199, 80)
YELLOW = (255, 218, 63)
RED = (241, 68, 66)

ARROWS = {
    pg.K_RIGHT: Heading.EAST, pg.K_d: Heading.EAST,
    pg.K_DOWN: Heading.SOUTH, pg.K_s: Heading.SOUTH,
    pg.K_LEFT: Heading.WEST, pg.K_a: Heading.WEST,
    pg.K_UP: Heading.NORTH, pg.K_w: Heading.NORTH,
}

CAMERA_KEYS = {
    Heading.EAST: "right", Heading.WEST: "left", Heading.NORTH: "up", Heading.SOUTH: "down",
}


class CameraPreview:
    title = "Game Control Window | Marker Snake"

    def __init__(self, size, position):
        self.size = size
        self.position = position
        self.opened = False
        self.previous_frame = None
        self.previous_label = None

    def close(self):
        if self.opened:
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass
        self.opened = False
        self.previous_frame = self.previous_label = None

    def present(self, state, frame, game_focused):
        if state not in ("Opening", "Waiting", "Live"):
            self.close()
            return False
        if self.opened:
            try:
                visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_AUTOSIZE) >= 0
            except cv2.error:
                visible = False
            if not visible:
                self.close()
                return True
        if not self.opened:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.title, self.size, self.size)
            cv2.moveWindow(self.title, *self.position)
            self.opened = True

        label = "" if game_focused else "Click the game window to steer"
        if frame is None:
            status = "Opening camera" if state == "Opening" else "Waiting for camera"
        elif frame.marker is None:
            status = "Show a green marker"
        elif frame.heading is not None:
            status = frame.heading.name.title()
        else:
            status = "Marker detected"
        tag = (label, status)
        if frame is not self.previous_frame or tag != self.previous_label:
            picture = frame.bgr.copy() if frame is not None else np.zeros((FRAME_SIDE, FRAME_SIDE, 3), dtype=np.uint8)
            if frame is not None and frame.marker is not None:
                for a, b in zip(frame.trail, frame.trail[1:]):
                    cv2.line(picture, a, b, (35, 55, 235), 2, cv2.LINE_AA)
                marker = frame.marker
                cv2.circle(picture, marker.circle_center, marker.radius, (0, 220, 255), 2, cv2.LINE_AA)
                cv2.circle(picture, marker.centroid, 4, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.rectangle(picture, (0, 0), (FRAME_SIDE, 39), (15, 20, 17), -1)
            cv2.putText(picture, status, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 1, cv2.LINE_AA)
            if label:
                cv2.rectangle(picture, (0, FRAME_SIDE - 34), (FRAME_SIDE, FRAME_SIDE), (15, 20, 17), -1)
                cv2.putText(picture, label, (15, FRAME_SIDE - 11),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.53, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imshow(self.title, picture)
            self.previous_frame, self.previous_label = frame, tag
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            self.close()
            return True
        return False


class Application:
    def __init__(self, camera):
        pg.display.init()
        pg.font.init()
        self.camera = camera
        self.board = Board()
        self.clock = pg.time.Clock()
        video = pg.display.Info()
        preview_size = max(210, min(438, round(video.current_w * 0.31), video.current_h - 105))
        fraction = min(1, (video.current_w - preview_size - 72) / SIZE[0], (video.current_h - 94) / SIZE[1])
        initial = tuple(round(value * max(0.45, fraction)) for value in SIZE)
        self.window = pg.display.set_mode(initial, pg.RESIZABLE)
        self.user32 = ctypes.WinDLL("user32") if sys.platform == "win32" else None
        left = max(12, (video.current_w - initial[0] - preview_size - 20) // 2)
        top = 26
        if self.user32 is not None:
            self.user32.GetForegroundWindow.restype = wintypes.HWND
            position = self.user32.SetWindowPos
            position.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, wintypes.UINT]
            handle = pg.display.get_wm_info().get("window")
            if handle:
                position(handle, None, left, top, 0, 0, 0x0015)
        self.preview = CameraPreview(preview_size, (left + initial[0] + 20, top + 8))
        self.canvas = pg.Surface(SIZE, depth=32)
        self.destination = self.window.get_rect()
        regular = pg.font.match_font("segoeui,dejavusans,arial")
        bold = pg.font.match_font("segoeui,dejavusans,arial", bold=True)
        self.fonts = {name: pg.font.Font(face, size) for name, face, size in (
            ("title", bold, 46), ("dialog", bold, 37), ("number", bold, 26),
            ("heading", bold, 19), ("button", bold, 15), ("body", regular, 16), ("small", regular, 13),
        )}
        self.camera_state = None

    def text(self, label, position, style="body", color=TEXT, centered=False):
        words = self.fonts[style].render(label, True, color)
        position = words.get_rect(center=position) if centered else position
        self.canvas.blit(words, position)

    def button(self, rect, label, primary=False):
        color = YELLOW if primary else (34, 39, 37)
        pg.draw.rect(self.canvas, color, rect)
        if not primary:
            pg.draw.rect(self.canvas, EDGE, rect, 1)
        self.text(label, rect.center, "button", PITCH if primary else TEXT, centered=True)

    def camera_button(self, state):
        if state in ("Off", "Unavailable"):
            self.camera.enable()
        elif state != "Stopping":
            self.camera.disable()

    def play_button(self):
        if self.board.state == "paused":
            self.board.pause()
        elif self.board.state != "playing":
            self.board.reset()

    def handle_events(self, state):
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return False
            if event.type == pg.VIDEORESIZE:
                self.window = pg.display.set_mode((max(512, event.w), max(338, event.h)), pg.RESIZABLE)
            if event.type == pg.KEYDOWN:
                key = event.key
                if key == pg.K_ESCAPE:
                    return False
                if key in ARROWS:
                    self.board.request_turn(ARROWS[key])
                elif key in (pg.K_RETURN, pg.K_KP_ENTER):
                    self.play_button()
                elif key == pg.K_SPACE:
                    self.board.pause()
                elif key == pg.K_c:
                    self.camera_button(state)
            if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                x = (event.pos[0] - self.destination.x) * SIZE[0] / self.destination.w
                y = (event.pos[1] - self.destination.y) * SIZE[1] / self.destination.h
                if CAMERA.collidepoint(x, y):
                    self.camera_button(state)
                elif ACTION.collidepoint(x, y) and self.board.state != "playing":
                    self.play_button()
        return True

    def update(self, elapsed, now):
        state = self.camera.state(now)
        if state != self.camera_state:
            self.camera_state = state
            pg.display.set_caption("Marker Snake | Camera " + state.lower())
        focused = self.game_focused()
        frame = self.camera.latest if state == "Live" else None
        if self.preview.present(state, frame, focused):
            self.camera.disable()
            state = "Stopping"
        for heading, captured_at in self.camera.take_commands():
            if state == "Live" and self.board.state == "playing" and now - captured_at < 0.25:
                if self.game_focused():
                    try:
                        pyautogui.press(CAMERA_KEYS[heading], _pause=False)
                    except pyautogui.FailSafeException:
                        self.camera.disable()
                        break
        self.board.advance(elapsed)

    def game_focused(self):
        if self.user32 is None:
            return pg.key.get_focused()
        handle = pg.display.get_wm_info().get("window")
        return bool(handle and self.user32.GetForegroundWindow() == handle)

    def draw_layout(self):
        self.canvas.fill(PAGE)
        pg.draw.rect(self.canvas, LEAF, (26, 31, 5, 60))
        self.text("Marker Snake", (46, 20), "title")
        self.text("Webcam controls", (49, 77), color=MUTED)
        self.text("BEST", (608, 32), "small", MUTED)
        self.text(str(self.board.best), (608, 51), "number", YELLOW)
        pg.draw.line(self.canvas, EDGE, (26, 104), (702, 104))
        pg.draw.rect(self.canvas, CARD, (26, 118, 676, 536))
        pg.draw.rect(self.canvas, EDGE, (26, 118, 676, 536), 1)
        self.text("Arrows / WASD  |  Space to pause  |  Esc to quit", (44, 671), "small", MUTED)
        status_color = LEAF if self.camera_state == "Live" else MUTED
        camera_detail = self.camera.error if self.camera_state == "Unavailable" else "Camera " + self.camera_state.lower()
        self.text(camera_detail, (44, 690), "small", status_color)
        labels = {"Off": "Enable camera", "Unavailable": "Retry camera", "Stopping": "Closing camera"}
        self.button(CAMERA, labels.get(self.camera_state, "Disable camera"))

    def draw_game(self):
        phases = {"ready": "Ready", "playing": "Playing", "paused": "Paused", "lost": "Game over", "won": "Board cleared"}
        pg.draw.circle(self.canvas, LEAF, (48, 138), 4)
        self.text(phases[self.board.state], (61, 127), "heading")
        self.text("Score  {}".format(self.board.score), (GRID.right - 96, 128), "button")
        pg.draw.rect(self.canvas, PITCH, GRID)
        for x in range(GRID.x, GRID.right, CELL):
            pg.draw.line(self.canvas, LINE, (x, GRID.top), (x, GRID.bottom - 1))
        for y in range(GRID.y, GRID.bottom, CELL):
            pg.draw.line(self.canvas, LINE, (GRID.left, y), (GRID.right - 1, y))
        if self.board.target is not None:
            x, y = self.board.target
            pg.draw.rect(self.canvas, RED, (GRID.x + x * CELL + 3, GRID.y + y * CELL + 3, CELL - 5, CELL - 5))
        for index, (x, y) in enumerate(self.board.body):
            xpos, ypos = GRID.x + x * CELL + 2, GRID.y + y * CELL + 2
            section = pg.Rect(xpos, ypos, CELL - 3, CELL - 3)
            pg.draw.rect(self.canvas, YELLOW if index == 0 else LEAF, section)
            if index == 0:
                dx, dy = self.board.heading.value
                for side in (-1, 1):
                    point = (section.centerx + dx * 4 - dy * side * 4,
                             section.centery + dy * 4 + dx * side * 4)
                    pg.draw.circle(self.canvas, PITCH, point, 2)
        if self.board.state == "playing":
            return
        state = self.board.state
        title = {"ready": "Start a round", "paused": "Paused", "lost": "Game over", "won": "Board cleared"}[state]
        detail = "Steer with the webcam or keyboard." if state in ("ready", "paused") else "Score  {}".format(self.board.score)
        label = {"ready": "Play", "paused": "Resume", "lost": "Play again", "won": "Play again"}[state]
        center_x = GRID.centerx
        dialog = pg.Rect(center_x - 189, 307, 378, 196)
        pg.draw.rect(self.canvas, (1, 2, 1), dialog.move(4, 4))
        pg.draw.rect(self.canvas, PITCH, dialog)
        pg.draw.rect(self.canvas, EDGE, dialog, 1)
        self.text(title, (center_x, 355), "dialog", LEAF if state == "ready" else TEXT, centered=True)
        self.text(detail, (center_x, 408), color=MUTED, centered=True)
        self.button(ACTION, label, primary=True)

    def draw(self):
        self.draw_layout()
        self.draw_game()
        width, height = self.window.get_size()
        factor = min(width / SIZE[0], height / SIZE[1])
        scaled = tuple(round(value * factor) for value in SIZE)
        self.destination.size = scaled
        self.destination.center = self.window.get_rect().center
        self.window.fill(PAGE)
        image = self.canvas if scaled == SIZE else pg.transform.smoothscale(self.canvas, scaled)
        self.window.blit(image, self.destination)
        pg.display.flip()

    def run(self, auto_camera=True):
        try:
            if auto_camera:
                self.camera.enable()
            while True:
                elapsed = self.clock.tick(60) / 1000
                now = monotonic()
                if not self.handle_events(self.camera.state(now)):
                    break
                self.update(elapsed, now)
                self.draw()
        finally:
            self.preview.close()
            self.camera.close()
            pg.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play Snake with a green marker or the keyboard.")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index, default 0")
    parser.add_argument("--keyboard", action="store_true", help="Start with the camera off")
    args = parser.parse_args()
    Application(Webcam(args.camera_index)).run(auto_camera=not args.keyboard)
