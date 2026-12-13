"""Command-line entry points for play, trial collection, and analysis."""

import argparse
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from .config import Mode, Settings


def vision_options(parser: argparse.ArgumentParser, modes: tuple[str, ...]) -> None:
    parser.add_argument("--mode", choices=modes, default=Mode.COLOR.value, help="Tracking configuration")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--backend", choices=("auto", "msmf", "dshow"), default="auto")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--max-fps", type=int, default=30)
    parser.add_argument("--min-confidence", type=float, default=0.55)
    parser.add_argument("--sensitivity", type=float, default=1.0)
    parser.add_argument("--hand", choices=("any", "left", "right"), default="any")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))


def parse(argv: list[str] | None = None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(prog="python -m visionsnake", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    play = commands.add_parser("play", help="Open the game and vision dashboard")
    vision_options(play, ("A", "C", "D"))
    source = play.add_mutually_exclusive_group()
    source.add_argument("--keyboard", action="store_true", help="Start with the camera off")
    source.add_argument("--demo", action="store_true", help="Use an animated synthetic marker")
    play.add_argument("--pause-gesture", action="store_true", help="Enable hold-to-pause in hand mode")
    play.add_argument("--seed", type=int)
    play.add_argument("--high-score", type=Path, default=Path(".visionsnake/high_score.txt"))
    play.add_argument("--smoke-frames", type=int, help="Exit after rendering this many frames")

    collect = commands.add_parser("collect", help="Run a labeled live webcam session")
    vision_options(collect, tuple(mode.value for mode in Mode))
    collect.add_argument("--participant", required=True, help="Pseudonymous participant ID")
    collect.add_argument("--lighting", required=True)
    collect.add_argument("--distance-cm", type=float, required=True)
    collect.add_argument("--background", required=True)
    collect.add_argument("--notes", default="")
    collect.add_argument("--repeats", type=int, default=5, help="Trials per gesture and neutral condition")
    collect.add_argument("--recovery-trials", type=int, default=3)
    collect.add_argument("--seed", type=int, default=2026)
    collect.add_argument("--preparation-s", type=float, default=1.5)
    collect.add_argument("--window-s", type=float, default=1.6)
    collect.add_argument("--recovery-window-s", type=float, default=5.0)
    collect.add_argument("--output", type=Path, default=Path("runs"))

    analyze = commands.add_parser("analyze", help="Summarize CSV sessions and plot real observations")
    analyze.add_argument("input", type=Path, help="One session directory or a root containing sessions")
    analyze.add_argument("--output", type=Path, default=Path("reports"))
    analyze.add_argument("--no-plots", action="store_true")
    analyze.add_argument("--allow-synthetic", action="store_true",
                         help="Include explicitly labeled synthetic fixtures in CSV outputs")
    return parser, parser.parse_args(argv)


def make_settings(args: argparse.Namespace) -> Settings:
    return Settings(mode=Mode(args.mode), sensitivity=args.sensitivity, handedness=args.hand,
                    pause_gesture=getattr(args, "pause_gesture", False),
                    model=args.model, camera_index=args.camera_index, camera_backend=args.backend,
                    width=args.width, height=args.height, max_fps=args.max_fps,
                    min_confidence=args.min_confidence)


def main(argv: list[str] | None = None) -> int:
    parser, args = parse(argv)
    try:
        if args.command == "analyze":
            from .analysis import analyze

            groups = analyze(args.input, args.output, allow_synthetic=args.allow_synthetic, plots=not args.no_plots)
            print(f"Wrote {len(groups)} comparison groups to {args.output.resolve()}")
            return 0

        import pygame as pg

        from .camera import CameraWorker, SyntheticCapture
        from .ui import Dashboard

        settings = make_settings(args)
        if args.command == "play":
            if args.smoke_frames is not None and args.smoke_frames < 1:
                parser.error("--smoke-frames must be positive")
            worker = CameraWorker(settings, source=SyntheticCapture) if args.demo else CameraWorker(settings)
            try:
                Dashboard(worker, args.high_score, seed=args.seed, demo=args.demo).run(
                    enable_camera=not args.keyboard, frame_limit=args.smoke_frames)
            except pg.error as error:
                parser.error(f"Pygame display error: {error}")
            return 0

        from .recording import Conditions, Recorder
        from .trials import TrialController, TrialPlan

        if not isfinite(args.distance_cm) or args.distance_cm <= 0:
            parser.error("--distance-cm must be a positive finite number")
        if not all(value.strip() for value in (args.lighting, args.background, args.participant)):
            parser.error("Provide nonempty participant, lighting, and background labels")
        if settings.mode == Mode.HAND and not settings.model.is_file():
            parser.error("Hand model missing. See README or pass --model.")
        conditions = Conditions(args.participant.strip(), args.lighting.strip(), args.distance_cm,
                                args.background.strip(), args.notes)
        plan = TrialPlan(args.repeats, args.recovery_trials, args.seed, args.preparation_s,
                         args.window_s, args.recovery_window_s)
        recorder = Recorder(args.output, settings, conditions, "webcam", asdict(plan))
        print(f"Recording webcam-derived observations in {recorder.directory.resolve()}", flush=True)
        try:
            Dashboard(CameraWorker(settings, on_result=recorder.record_frame),
                      Path(".visionsnake/high_score.txt"), trials=TrialController(plan, recorder)).run()
        except pg.error as error:
            parser.error(f"Pygame display error: {error}")
        finally:
            recorder.close()
        return 0
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
