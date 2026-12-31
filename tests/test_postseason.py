"""The play-in and playoff games: which games the hub reads, and which rows count as the postseason's."""
import sys
from pathlib import Path

import numpy as np

from nba_depth_chart import hub


def test_the_games_read():
    w, p = hub._games()
    assert w == "(GAME_ID like '002%') and GAME_DATE >= ? and GAME_DATE < ?" and p == []          # the regular season only, as before
    w, p = hub._games((2025,))
    assert p == ["24"] and "substr(GAME_ID, 1, 3) in ('004', '005')" in w and "substr(GAME_ID, 4, 2) in (?)" in w
    assert w.count("?") == 3 and "006" not in w and "001" not in w                                  # never the Cup final, nor preseason


def test_the_postseason_rows():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from state_history import _post
    assert _post(["0022400061", "0042400101", "0052400111", "0062400001", "0012400001"]).tolist() == [False, True, True, False, False]
    assert _post(np.array([], dtype=object)).tolist() == []
