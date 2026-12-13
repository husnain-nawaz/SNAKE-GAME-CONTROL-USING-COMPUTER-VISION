from collections import deque

from visionsnake.game import Action, Game, GameEvent, State, read_high_score, save_high_score
from visionsnake.signals import Gesture


def test_seed_and_fixed_step_are_reproducible():
    left, right = Game(seed=51), Game(seed=51)
    for game in (left, right):
        game.dispatch(GameEvent(Action.PLAY))
    for elapsed in (100, 100, 130):
        left.advance(elapsed)
    right.advance(330)
    assert (left.body, left.food, left.elapsed_ms) == (right.body, right.food, right.elapsed_ms)


def test_reverse_and_multiple_turns_between_ticks_are_rejected():
    game = Game()
    game.dispatch(GameEvent(Action.PLAY))
    assert not game.dispatch(GameEvent(Action.TURN, Gesture.LEFT))
    assert game.dispatch(GameEvent(Action.TURN, Gesture.UP))
    assert not game.dispatch(GameEvent(Action.TURN, Gesture.LEFT))
    game.step()
    assert game.direction == (0, -1)
    assert game.dispatch(GameEvent(Action.TURN, Gesture.LEFT))


def test_score_growth_restarts_and_pauses():
    game = Game()
    game.dispatch(GameEvent(Action.PLAY))
    x, y = game.body[0]
    game.food = (x + 1, y)
    game.dispatch(GameEvent(Action.PAUSE))
    game.advance(1000)
    assert game.body[0] == (x, y)
    game.dispatch(GameEvent(Action.PLAY))
    game.advance(165)
    assert (game.score, game.best, len(game.body)) == (10, 10, 4)
    assert game.food not in game.body
    game.dispatch(GameEvent(Action.RESTART))
    assert (game.score, game.best, game.state) == (0, 10, State.PLAYING)


def test_tail_vacancy_and_collisions():
    game = Game(columns=6, rows=5)
    game.dispatch(GameEvent(Action.PLAY))
    game.body = deque([(2, 2), (2, 3), (3, 3), (3, 2)])
    game.food = (5, 4)
    game.step()
    assert game.body[0] == (3, 2)
    game.body = deque([(2, 2), (2, 3), (3, 3), (3, 2), (4, 2)])
    game.step()
    assert game.state == State.OVER
    game.dispatch(GameEvent(Action.RESTART))
    game.body = deque([(5, 2), (4, 2), (3, 2)])
    game.step()
    assert game.state == State.OVER


def test_full_board_and_saved_score(tmp_path):
    game = Game(columns=6, rows=2)
    game.dispatch(GameEvent(Action.PLAY))
    game.body = deque([(4, 0)] + [(x, 0) for x in range(3, -1, -1)] +
                      [(x, 1) for x in range(6)])
    game.food = (5, 0)
    game.step()
    assert (game.state, game.food, game.score) == (State.WON, None, 10)
    path = tmp_path / "scores" / "best.txt"
    assert read_high_score(path) == 0
    save_high_score(path, 20)
    save_high_score(path, 10)
    assert read_high_score(path) == 20
