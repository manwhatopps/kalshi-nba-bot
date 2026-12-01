import numpy as np
import pandas as pd
import pytest

from src.data import kalshi_history as kh
from src.data import odds_benchmark as ob
from src.data.common import norm_name, split_game_code, team_code


def test_name_key_joins_sources():
    assert norm_name("Nikola Jokić") == "nikola jokic"
    assert norm_name("Jaren Jackson Jr.") == norm_name("Jaren Jackson")
    assert norm_name("De'Aaron Fox") == "deaaron fox"
    assert norm_name(None) == ""


def test_game_code_splits_date_and_teams():
    assert split_game_code("nba", "26DEC01ATLMIA") == (pd.Timestamp("2026-12-01"), "ATL", "MIA")
    assert split_game_code("nfl", "26OCT25LARLV") == (pd.Timestamp("2026-10-25"), "LAR", "LV")
    assert split_game_code("nfl", "25NOV16KCDEN") == (pd.Timestamp("2025-11-16"), "KC", "DEN")
    assert split_game_code("nfl", "26JAN18LACHI")[1:] == ("LAR", "CHI")          # last season's code for the Rams
    assert split_game_code("nba", "garbage") is None
    assert team_code("nba", "GS") == "GSW" and team_code("nfl", "LA") == "LAR"


def test_protected_and_standard_series_are_distinct():
    assert kh.series_stat("nba", "KXNBAREB") == ("reb", False)
    assert kh.series_stat("nba", "KXNBAREBPROT") == ("reb", True)
    assert kh.series_stat("nfl", "KXNFLRECYDSPROT") == ("rec_yds", True)
    assert kh.series_stat("nfl", "KXNFLANYTD") == ("td", False)
    assert kh.series_stat("nba", "KXNBA2D") == (None, False)
    assert kh.series_stat("nba", "KXNFLREC") == (None, False)


def test_lines_come_from_where_the_ladder_crosses_half():
    q = pd.DataFrame([
        ("g", "AAA", "BBB", "total", "", 219.5, 0.70), ("g", "AAA", "BBB", "total", "", 224.5, 0.50), ("g", "AAA", "BBB", "total", "", 229.5, 0.30),
        ("g", "AAA", "BBB", "spread", "BBB", 2.5, 0.60), ("g", "AAA", "BBB", "spread", "BBB", 6.5, 0.40),
        ("g", "AAA", "BBB", "spread", "AAA", 2.5, 0.20)],
        columns=["game", "away", "home", "kind", "team", "strike", "price"])
    r = kh.lines_from_quotes(q).iloc[0]
    assert r.total == pytest.approx(224.5)
    assert r.home_spread == pytest.approx(4.5)                                   # home favoured by 4.5
    logs = pd.DataFrame({"game_date": [pd.Timestamp("2026-01-01")] * 2, "team": ["AAA", "BBB"]})
    lines = pd.DataFrame({"game": ["g"], "game_date": [pd.Timestamp("2026-01-01")], "away": ["AAA"], "home": ["BBB"],
                          "home_spread": [4.5], "total": [224.5]})
    out = kh.attach_lines(logs, lines).set_index("team")
    assert out.loc["BBB", "spread"] == 4.5 and out.loc["AAA", "spread"] == -4.5 and (out.total == 224.5).all()


def test_devig_math():
    assert ob.american_to_prob(-110) == pytest.approx(110 / 210)
    assert ob.american_to_prob(150) == pytest.approx(0.4)
    assert ob.decimal_to_prob(2.5) == pytest.approx(0.4)
    o, u = ob.devig(ob.american_to_prob(-110), ob.american_to_prob(-110))
    assert o == pytest.approx(0.5) and u == pytest.approx(0.5)
    o, u = ob.devig(ob.american_to_prob(-150), ob.american_to_prob(120))
    assert o + u == pytest.approx(1) and o == pytest.approx(0.6 / (0.6 + 100 / 220))
    po, pu = ob.devig(0.80, 0.25, "power")
    assert po + pu == pytest.approx(1, abs=1e-9) and po < 0.80 and pu < 0.25
    assert (0.25 - pu) / 0.25 > (0.80 - po) / 0.80                               # the longshot gives up more
    with pytest.raises(ValueError):
        ob.devig(1.2, 0.3)


def test_book_line_is_moved_to_kalshi_line():
    assert ob.move_line(0.5, 24.5, 24.5, 6.0) == pytest.approx(0.5)
    assert ob.move_line(0.5, 24.5, 29.5, 6.0) < 0.25
    book = pd.DataFrame({"name_key": ["a b"], "stat": ["pts"], "book_line": [24.5], "p_over": [0.5], "book": ["x"], "event": ["e"]})
    assert ob.kalshi_line_prob(book, "a b", "pts", 25, 6.0) == pytest.approx(0.5)
    assert ob.kalshi_line_prob(book, "a b", "pts", 30, 6.0) == pytest.approx(ob.move_line(0.5, 24.5, 29.5, 6.0))
    assert ob.kalshi_line_prob(book, "nobody", "pts", 25, 6.0) is None
    assert ob.fetch_props("nba", None).empty
