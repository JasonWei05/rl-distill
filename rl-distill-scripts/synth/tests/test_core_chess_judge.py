"""tasks.Chess's judge on hand-built puzzle rows (no chess files): the score is the solution's moves in a well-formed
response (exactly one </T>, counted as tokens), castling is right for either colour, and lenient is the released reward."""

import torch

from tasks import ENV, KEPT, Chess, _castling

TASK = Chess(832, bos=True)
IDS = TASK.ids
# after 4. d3 Black is to move and castles short; after 4... O-O 5. Nc3 d6 White does
GAME = "P e2 e4 P e7 e5 N g1 f3 N g8 f6 B f1 c4 B f8 c5 P d2 d3"


def ids(text):
    return [IDS[w] for w in text.split()]


def row(game, script):
    """A puzzle row's prompt slot: <bos> game <T> | pad | the script | pad."""
    prompt, script = [TASK.PAD] + ids(game) + [TASK.T], ids(script)
    return prompt + [0] * (TASK.slot - len(prompt)) + script + [0] * (TASK.prompt_len - TASK.slot - len(script))


def judge(rows, responses, which=None):
    st = TASK.parse(torch.tensor(rows))
    width = max(map(len, responses))
    resp = torch.tensor([r + [0] * (width - len(r)) for r in responses])
    out = TASK.judge(resp, st, torch.tensor(which if which is not None else [0] * len(responses)))
    assert (out["strict"] == out["score"]).all()
    return st, [(int(s), int(le)) for s, le in zip(out["score"], out["lenient"])]


def test_castling_is_right_for_either_colour():
    """A solution move that is a castling is O-O / O-O-O for White and Black alike (the released reward reads every
    castling as White's, so Black's never scores); its squares written as a king move are the same move; the other
    castling is wrong."""
    black = row(GAME, "e8 g8 <sep> <call_env>")
    white = row(GAME + " O-O N b1 c3 P d7 d6", "e1 g1 <sep> <call_env>")
    answers = [ids("</T> O-O <call_env>"), ids("</T> K e8 g8 <call_env>"), ids("</T> O-O-O <call_env>"), ids("</T> K e1 g1 <call_env>")]
    st, got = judge([black, white], answers * 2, [0] * 4 + [1] * 4)
    assert st["gt"] == [["e8g8"], ["e1g1"]] and st["castle"] == [["O-O"], ["O-O"]]
    assert got == [(1, 0), (1, 1), (0, 0), (0, 0),   # Black: lenient reads O-O as e1g1
                   (1, 1), (0, 0), (0, 0), (1, 1)]


def test_a_castling_word_is_wrong_where_the_move_is_not_a_castling():
    """The king is followed through the game, the solver's moves and the replies: e8g8 by another piece (the king has
    left e8) is not O-O, and after the solver's king moves in the line its later e8g8 is not one either. The released
    reward takes O-O for any e1g1."""
    words = str.split
    assert _castling(words(GAME), ["e8g8"], [[]]) == ["O-O"]
    moved = "P e2 e4 P e7 e5 N g1 f3 K e8 e7 N b1 c3 Q d8 e8 P d2 d3"     # Black's king on e7, its queen on e8
    assert _castling(words(moved), ["e8g8"], [[]]) == [None]
    back = moved + " K e7 d8 P a2 a3 Q e8 e7 P a3 a4 K d8 e8 P a4 a5"     # the king back on e8: it cannot castle, and
    assert _castling(words(back), ["e8g8"], [[]]) == ["O-O"]              # a two-file king move cannot be the solution
    # White to move after 4... O-O: 5. Ke2 (the king leaves e1), reply, then e1g1 is a rook's or queen's move
    line = _castling(words(GAME + " O-O"), ["e1e2", "e1g1"], [words("P d7 d6"), []])
    assert line == [None, None]
    # the sides alternate through the line: Black plays e7e5, White replies Nf3, and Black's e8g8 is its castling
    assert _castling(words("P e2 e4"), ["e7e5", "e8g8"], [words("N g1 f3"), []]) == [None, "O-O"]
    rook = row("P e2 e4 P e7 e5 K e1 e2 P d7 d6 R h1 e1 P a7 a6", "e1 g1 <sep> <call_env>")  # White's rook on e1
    st, got = judge([rook], [ids("</T> O-O <call_env>"), ids("</T> R e1 g1 <call_env>")])
    assert st["castle"] == [[None]] and got == [(0, 1), (1, 1)]


def test_exactly_one_closing_think_token():
    """The score needs exactly one </T> and no <T> among the response's tokens, the </T> before the first <call_env>,
    one complete move before every <call_env> and nothing after the last; the lenient reward takes most of the rest.
    decode glues any word after a piece letter, so the </T> are counted as tokens."""
    two = row(GAME + " O-O", "c1 g5 <sep> P h7 h6 <call_env> g5 h4 <sep> <call_env>")
    reply = [t + ENV for t in ids("P h7 h6")]
    good = ids("N f3 e5 <sep> P d3 d4 </T> B c1 g5 <call_env>") + reply + ids("B g5 h4 <call_env>")
    close = good.index(TASK.T_END)
    cases = {
        "the traces' layout": (good, (1, 1)),
        "no thinking": (good[close:], (1, 1)),
        "a second </T> glued into a move": (ids("N </T> e4 <sep> </T> B c1 g5 <call_env>") + reply + ids("B g5 h4 <call_env>"), (0, 1)),
        "a second </T> after the first": (good[:close] + [TASK.T_END] + good[close:], (0, 1)),
        "a second </T> in the second answer": (good[:-4] + [TASK.T_END] + good[-4:], (0, 1)),
        "a <T>": ([TASK.T] + good, (0, 1)),
        "no </T>": (good[close + 1:], (0, 1)),
        "the move taken from the thinking": (ids("B c1 g5 </T> <call_env>") + reply + ids("B g5 h4 <call_env>"), (0, 1)),
        "two moves before a call": (good[:close + 1] + ids("P a2 a3") + good[close + 1:], (0, 0)),
        "a sampled pad": (good[:2] + [TASK.PAD + KEPT] + good[2:], (0, 1)),
        "one call of two": (good[:good.index(TASK.CALL) + 1], (0, 0)),
        "a wrong second move": (good[:-4] + ids("B g5 f4 <call_env>"), (0, 0)),
    }
    st, got = judge([two], [r for r, _ in cases.values()])
    assert st["gt"] == [["c1g5", "g5h4"]] and st["castle"] == [[None, None]]
    assert dict(zip(cases, got)) == {name: want for name, (_, want) in cases.items()}
