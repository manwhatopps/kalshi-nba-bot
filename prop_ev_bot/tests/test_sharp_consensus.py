import datetime as dt
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from src.signals import sharp_consensus as S
from tests.conftest import run

FIX = Path(__file__).parent / "fixtures" / "odds_nba.json"
DAY = dt.date(2026, 12, 2)                        # 00:30 UTC on Dec 3 is the evening of Dec 2 in the US


def q(book, over, under, point=6.5, player="Trae Young", stat="ast"):
    return S.Quote(book, "nba", DAY, "ATL", "MIA", player, S.player_key(player), stat, point, over, under, 1e9)


# ---------------------------------------------------------------- 1. exact line mapping and names
def test_half_point_lines_map_to_exactly_one_kalshi_contract():
    assert S.kalshi_threshold(6.5) == 7                 # Over 6.5 == Kalshi 7+ YES, Under 6.5 == Kalshi 7+ NO
    assert S.kalshi_threshold(0.5) == 1 and S.kalshi_threshold(24.5) == 25 and S.kalshi_threshold("249.5") == 250
    assert S.book_point(7) == 6.5 and S.kalshi_threshold(S.book_point(7)) == 7
    for whole in (6, 7.0, 8):
        assert S.kalshi_threshold(whole) is None        # a whole-number line can push: not the same question
    for bad in (6.25, -0.5, None, "abc", float("nan")):
        assert S.kalshi_threshold(bad) is None


def test_over_6_5_is_never_matched_to_6_plus_or_8_plus():
    quotes = [q(b, -110, -110) for b in ("pinnacle", "draftkings", "fanduel")]
    sb = S.SharpBook(S.consensus(quotes))
    f, why = sb.lookup("nba", DAY, "ATL", "MIA", "Trae Young", "ast", 7)
    assert f is not None and f.ok and f.p_yes == pytest.approx(0.5)
    for n in (6, 8):
        f, why = sb.lookup("nba", DAY, "ATL", "MIA", "Trae Young", "ast", n)
        assert f is None and "no book line at exactly" in why and "6.5" in why and "skipped" in why


def test_names_are_normalised_and_aliased():
    assert S.player_key("Jaren Jackson Jr.") == S.player_key("Jaren Jackson") == "jaren jackson"
    assert S.player_key("Nikola Jokić") == "nikola jokic" and S.player_key("P.J. Washington") == S.player_key("PJ Washington")
    assert S.player_key("De'Aaron Fox") == S.player_key("DeAaron Fox")
    assert S.player_key("Robert Williams III") == "robert williams" and S.player_key("Gary Payton II") == "gary payton"
    assert S.player_key("Nic Claxton") == S.player_key("Nicolas Claxton")
    assert S.player_key("Hollywood Brown") == S.player_key("Marquise Brown")
    assert S.player_key("Amon-Ra St. Brown") == S.player_key("AmonRa St Brown")
    assert S.player_key("Cam Thomas") != S.player_key("Cam Thomason")


def test_team_and_date_must_agree_before_a_match():
    sb = S.SharpBook(S.consensus([q(b, -110, -110) for b in ("pinnacle", "draftkings", "fanduel")]))
    assert sb.lookup("nba", DAY, "ATL", "MIA", "Trae Young", "ast", 7)[0] is not None
    assert sb.lookup("nba", DAY + dt.timedelta(days=1), "ATL", "MIA", "Trae Young", "ast", 7) == (None, "no sportsbook prices for this game")
    assert sb.lookup("nba", DAY, "ATL", "BOS", "Trae Young", "ast", 7)[0] is None             # other opponent
    assert sb.lookup("nba", DAY, "MIA", "ATL", "Trae Young", "ast", 7)[0] is None             # home and away swapped
    assert sb.lookup("nba", DAY, "ATL", "MIA", "Trae Young", "reb", 7)[1] == "no sportsbook lists this player and stat"
    assert sb.lookup("nfl", DAY, "ATL", "MIA", "Trae Young", "ast", 7)[0] is None


def test_fixture_is_parsed_like_a_live_response():
    quotes = S.load_fixture(FIX, "nba")
    assert {x.book for x in quotes} == {"pinnacle", "draftkings", "fanduel"}                  # Kalshi itself is never evidence
    assert all(x.away == "ATL" and x.home == "MIA" and x.date == DAY for x in quotes)
    assert not any(x.stat == "reb" and x.player == "Trae Young" for x in quotes)             # one-sided price: cannot be devigged
    fair = S.consensus(quotes)
    sb = S.SharpBook(fair, "fixture")
    trae, _ = sb.lookup("nba", DAY, "ATL", "MIA", "Trae Young", "ast", 10)
    assert trae.ok and trae.n_books == 3 and 0.52 < trae.p_yes < 0.56
    jjj, _ = sb.lookup("nba", DAY, "ATL", "MIA", "Jaren Jackson Jr.", "pts", 22)                # three spellings, one player
    assert jjj.ok and jjj.n_books == 3
    bam5, why = sb.lookup("nba", DAY, "ATL", "MIA", "Bam Adebayo", "ast", 5)                    # two books at 4.5, one at 3.5
    assert not bam5.ok and "only 2 books" in why
    assert sb.lookup("nba", DAY, "ATL", "MIA", "Bam Adebayo", "reb", 10)[0] is None            # 10.0 is a whole-number line
    assert sb.lookup("nba", DAY, "ATL", "MIA", "Bam Adebayo", "reb", 11)[0] is None


# ---------------------------------------------------------------- 2. devig and the consensus rules
@pytest.mark.parametrize("method", S.METHODS)
def test_devig_sums_to_one_and_is_symmetric(method):
    a, b = S.devig(S.american_to_prob(-110), S.american_to_prob(-110), method)
    assert a == pytest.approx(0.5) and b == pytest.approx(0.5)
    a, b = S.devig(S.american_to_prob(-250), S.american_to_prob(190), method)
    assert a + b == pytest.approx(1.0) and 0.5 < a < S.american_to_prob(-250) and 0 < b < S.american_to_prob(190)
    assert S.devig(0.6, 0.4, method) == pytest.approx((0.6, 0.4))                              # no margin: nothing to remove


def test_power_and_shin_take_more_margin_off_the_longshot_than_multiplicative():
    po, pu = S.american_to_prob(-400), S.american_to_prob(280)                                 # 0.800 + 0.263
    mult, power, shin = (S.devig(po, pu, m) for m in ("multiplicative", "power", "shin"))
    assert mult[0] == pytest.approx(po / (po + pu))
    k = np.log(power[1]) / np.log(pu)                                                          # power: both sides share one exponent
    assert po ** k + pu ** k == pytest.approx(1.0, abs=1e-6) and power[0] == pytest.approx(po ** k, abs=1e-6)
    assert power[1] < mult[1] and shin[1] < mult[1]                                            # longshot ends lower
    d, s = po - pu, po + pu
    z = ((s - 1) * (d * d - s)) / (s * (d * d - 1))                                            # Shin's closed form for two outcomes
    assert 0 < z < 0.1 and shin[0] == pytest.approx((np.sqrt(z * z + 4 * (1 - z) * po * po / s) - z) / (2 * (1 - z)), abs=1e-9)
    with pytest.raises(ValueError):
        S.devig(0.6, 0.5, "nonsense")
    with pytest.raises(ValueError):
        S.devig(1.2, 0.5)


def test_fewer_than_three_books_is_rejected():
    two = S.consensus([q("pinnacle", -110, -110), q("draftkings", -112, -108)])
    f = next(iter(two.values()))
    assert not f.ok and f.n_books == 2 and "need 3" in f.reason
    same_book_twice = S.consensus([q("pinnacle", -110, -110), q("pinnacle", -120, 100), q("draftkings", -110, -110)])
    assert next(iter(same_book_twice.values())).n_books == 2                                   # one vote per book
    three = S.consensus([q("pinnacle", -110, -110), q("draftkings", -112, -108), q("fanduel", -108, -112)])
    assert next(iter(three.values())).ok
    assert next(iter(S.consensus([q("pinnacle", -110, -110), q("draftkings", -110, -110)], min_books=2).values())).ok
    split = S.consensus([q("pinnacle", -110, -110, 6.5), q("draftkings", -110, -110, 6.5), q("fanduel", -110, -110, 7.5)])
    assert len(split) == 2 and not any(f.ok for f in split.values())                           # 2 books at 6.5 + 1 at 7.5 is not 3


def test_sharper_books_count_for_more():
    quotes = [q("pinnacle", -150, 125), q("ballybet", 110, -135), q("betus", 110, -135)]      # the sharp book says 59%, two soft books 46%
    f = next(iter(S.consensus(quotes, max_std=1.0).values()))
    plain = np.mean(list(f.books.values()))
    assert f.p_yes > plain + 0.04 and f.books["pinnacle"] == pytest.approx(S.devig(0.6, 100 / 225)[0])
    even = next(iter(S.consensus(quotes, max_std=1.0, weights={"pinnacle": 1, "ballybet": 1, "betus": 1}).values()))
    assert even.p_yes == pytest.approx(plain)


def test_disagreeing_books_are_rejected_as_a_stale_line():
    agree = [q("pinnacle", -110, -110), q("draftkings", -115, -105), q("fanduel", -108, -112)]
    assert next(iter(S.consensus(agree).values())).ok
    stale = agree[:2] + [q("fanduel", 170, -210)]                                              # one book has not moved
    f = next(iter(S.consensus(stale).values()))
    assert not f.ok and f.std > 0.03 and "books disagree" in f.reason
    broken = agree[:2] + [q("fanduel", 300, 300)]                                              # both sides +300: not a real two-way price
    assert next(iter(S.consensus(broken).values())).n_books == 2


# ---------------------------------------------------------------- the API client
def test_live_fetch_parses_events_reports_credits_and_never_leaks_the_key():
    event = json.loads(FIX.read_text())[0]
    future = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5)).isoformat().replace("+00:00", "Z")
    past = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    seen = []

    def handler(req):
        seen.append(req.url)
        assert req.url.params["apiKey"] == "SECRET-KEY"
        if req.url.path.endswith("/events"):
            return httpx.Response(200, json=[dict(event, commence_time=future, bookmakers=None), dict(event, id="started", commence_time=past)])
        assert "evt1" in req.url.path and req.url.params["oddsFormat"] == "american" and "player_assists" in req.url.params["markets"]
        return httpx.Response(200, json=dict(event, commence_time=future), headers={"x-requests-remaining": "480", "x-requests-used": "20"})

    quotes, meta = run(S.fetch_quotes("nba", "SECRET-KEY", transport=httpx.MockTransport(handler)))
    assert len(seen) == 2 and meta["events"] == 1 and meta["credits_remaining"] == "480"       # the started game is never requested
    assert len(quotes) == 10 and "SECRET-KEY" not in json.dumps(meta)

    def down(req):
        raise httpx.ConnectError(f"cannot reach {req.url}")

    quotes, meta = run(S.fetch_quotes("nba", "SECRET-KEY", transport=httpx.MockTransport(down)))
    assert quotes == [] and meta["errors"] == ["events: ConnectError"] and "SECRET-KEY" not in json.dumps(meta)
    quotes, meta = run(S.fetch_quotes("nba", "SECRET-KEY", transport=httpx.MockTransport(lambda r: httpx.Response(401))))
    assert quotes == [] and meta["errors"] == ["events: HTTP 401"]


def test_mock_events_use_the_same_format_and_only_exact_lines():
    c = [dict(away_name="Atlanta Hawks", home_name="Miami Heat", commence="2026-12-03T00:30:00Z", player="Trae Young", stat="ast", threshold=10, mid=0.5)]
    quotes = [x for ev in S.mock_events("nba", c) for x in S.parse_event("nba", ev)]
    assert len(quotes) == 5 and all(x.point == 9.5 for x in quotes)
    f = next(iter(S.consensus(quotes).values()))
    assert f.ok and f.threshold == 10 and abs(f.p_yes - 0.5) < 0.02
