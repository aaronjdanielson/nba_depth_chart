"""The production model in one document, ``docs/production_model.md``: the chart in service, how it was trained, and every learned
parameter at full precision.

Everything in it is read from this repository: ``artifacts/IN_SERVICE.json`` and the version's ``chart.json`` and ``provenance.json``,
and those of the entry law in service, if any. An ensemble (``chart.Chart.members``) is described member by member: its law, what the
members share, and each member's weights and fits; a network that reads the window (``history.window``), with the window's weights. Nothing is read from the hub. ``scripts/promote.py`` writes it again whenever the chart in service changes; ``scripts/describe.py``
writes it on demand."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from nba_depth_chart import chart as C
from nba_depth_chart.history import WINDOW_DAYS
from nba_depth_chart.provenance import REPO
from nba_depth_chart.replacement import CONSTANTS, FIXED

DOC = REPO / "docs" / "production_model.md"
ARTIFACTS = REPO / "artifacts"

# What each weight multiplies. D: the starters of the team's last game who are not available tonight; o_j = 1 when D is not empty
# and j did not start that game. Definitions: docs/depth_chart.pdf.
INPUTS = {
    "start_long_logit": "log-odds of the long start rate (time constant 25 games), the rate kept within 0.01 and 0.99",
    "start_short": "short start rate (time constant 5 games)",
    "minutes_long_48": "long average of minutes a game, divided by 48",
    "played_long": "long share of available games in which the player played",
    "returning": "1 if the player missed at least one of this team's games since their last available one",
    "new_team": "1 if their last available game was for another team",
    "prev_started": "1 if they started the team's last game with a complete rotation",
    "local_rate": "ℓ: the share of this season's available games with the team that they started",
    "local_rate_x_games": "ℓ · min(n, 10) / 10, where n is the number of games ℓ rests on",
    "started_last2": "1 if they started both of the team's last two games this season",
    "minutes_short_48": "short average of minutes a game, divided by 48",
    "game_score_short_10": "game score per 36 minutes, time constant 5 games, pulled toward the league's rate by 60 minutes; divided by 10",
    "plus_minus_long_10": "plus-minus per 48 minutes, time constant 25 games, pulled toward zero by 300 minutes; divided by 10",
    "plus_minus_short_10": "the same with time constant 5 games; divided by 10",
    "promoted_half": "1 if they did not start the team's last complete game and were on court when its second half began",
    "pulled_half": "1 if they started it and were not on court when its second half began",
    "minutes_starter_10": "for a starter of the last complete game: their minutes in it less the long average, divided by 10",
    "minutes_reserve_10": "the same for a player who was available for it and did not start it",
    "margin_starter_10": "for a starter of the last complete game: the team's margin in its last game, within ±30, divided by 10",
    "start_run_log": "for a starter of the last complete game: log(1 + the starts in a row, this season, up to it)",
    "returning_x_start_long_logit": "returning × the log-odds of the long start rate",
    "returning_x_minutes_short_48": "returning × the short average of minutes / 48",
    "new_team_x_minutes_long_48": "new_team × the long average of minutes / 48",
    "start_long_logit_above_-2": "the log-odds of the long start rate above −2 (zero below)",
    "start_long_logit_above_0": "the log-odds of the long start rate above 0",
    "start_long_logit_above_2": "the log-odds of the long start rate above 2",
    "minutes_long_48_above_0.25": "the long average of minutes / 48 above 0.25 (12 minutes)",
    "minutes_long_48_above_0.5": "the long average of minutes / 48 above 0.5 (24 minutes)",
    "place_open": "o_j",
    "fills_missing": "o_j · log of the mean over D of fill(i → j): how often j has taken their place",
    "filled_by_missing": "o_j · log of the mean over D of fill(j → i): how often they have taken j's place",
    "starts_gained_missing": "sum over D of gain(i → j): how much more often j started the games they missed",
    "starts_gained_returning": "sum over the players back from an absence of their short start rate × gain(i → j): what j may give back",
    "starts_like_context": "n / (n + 1) · (k / n − ℓ_j): how much more often j started the season's earlier games with the same core players available",
    "first_game_back": "a starter's first game back: starts / (games + 1) over their last ten available games before the absence",
    "behind_missing": "sum over D of apart · fill · plays_more (i → j): how far j stands directly behind the missing",
    "guard_x_guards": "1 for a guard (either guard step) × the opponent's projected guards less δ̄₁",
    "big_x_bigs": "1 for a big (either big step) × the opponent's projected bigs less δ̄₂",
    "height_x_height": "the player's scaled height × the opponent's projected height less δ̄₃",
    "same_position": "1 for two players at one listed position",
    "two_bigs": "1 for two bigs",
    "two_guards": "1 for two guards",
    "depth_edge_starters": "the depth edge of two players who both started the team's last game",
    "depth_edge_other": "the depth edge of any other pair",
    "conflict": "closeness of their positions × (apart_ij + apart_ji): alike, and seldom on court together",
    "lift": "log of (seconds together + {apart_seconds:g}) / (seconds together expected from their minutes + {apart_seconds:g})",
    "height_change": "−(the five's summed scaled height less that of the team's last five)²; zero unless all of the last five are listed",
    "times_started": "log(1 + the times this five started the season's earlier complete games)",
    **{f"makeup_g{g}_b{b}": f"1 for a five of {g} guard{'s' * (g != 1)} and {b} big{'s' * (b != 1)} (either guard step, either big step), against two "
                            "guards and a big" for g, b in C.MAKEUP},
    "makeup_other": "1 for any other make-up",
}
CONSTANT_MEANING = {
    "league_fill": "r_d: the league's fill rate for two players 0 to 4 position steps apart (every substitution of 2018-19 to 2023-24)",
    "prior_openings": "openings of prior weight that pull a fill rate toward r_d",
    "prior_games": "games of prior weight in the starts gained",
    "positions": "the five listed positions, in order",
    "near_step": "the closeness of two positions falls by exp(−{near_step:g}) a step",
    "apart_seconds": "seconds added to the time a pair could have shared (apart, lift)",
    "game_seconds": "seconds of regulation (lift)",
    "core": "players in a team's core (starts in like games)",
    "context_fade": "fade per earlier game (starts in like games)",
    "context_prior": "games of prior weight (starts in like games)",
    "context_floor": "weight below which an earlier game is left out (starts in like games)",
    "back_games": "games before an absence over which a returning starter's start rate is taken",
    "back_prior": "games of prior weight toward zero in that rate",
    "game_score": "weights of the box score's numbers in the game score",
    "game_score_rate": "the league's game score a minute, 2018-19 to 2023-24",
    "game_score_minutes": "minutes of prior weight toward that rate",
    "plus_minus_minutes": "minutes of prior weight toward zero in plus-minus",
    "play_games": "time constants of recent play, in games",
    "clock_games": "time constants of the player's clock (start, minutes and played rates), in games",
    "clock_prior_games": "games of prior weight that pull the player's clock toward the league's running mean",
    "pair_fade": "fades a team game of the slow and the fast counts of the replacement history",
    "pair_season": "factor on the replacement history at a new season",
    "height_in": "centre and scale of the height feature, in inches",
    "half_second": "the second at which a game's second-half five is read",
    "margin_clip": "the last margin counts up to this many points either way",
    "dnp_reason_out": "true: a player the box score marks DNP for a reason other than the coach's decision was not available (`games.rosters`)",
}


# What each weight of the entry law multiplies, for j on the bench (``entry.py``)
ENTRY_INPUTS = {
    "fill": "Σ over the starters who leave, i: log of the rate at which j has taken i's place when i went out with j on the bench",
    "near": "Σ over i: closeness of their listed positions, exp(−{near_step} × the steps between them)",
    "apart": "Σ over i: the share of j's time spent without i, 1 − (seconds together) / (j's seconds + {apart_seconds:g})",
    "plays_less": "Σ over i: log of the rate at which i has played longer than j",
    "edge": "Σ over i: the depth edge from i to j, apart × fill × plays_more",
    "lift": "Σ over the players who stay on court, c: j and c on court together more than their minutes alone would give",
    "conflict": "Σ over c: closeness of position × how seldom j and c are on court together",
    "bigs": "1 for a big j × the bigs who stay on court",
    "guards": "1 for a guard j × the guards who stay on court",
}

# The basketball term for each input a reader meets under a code name, and what it measures. The code names stay: stored versions and
# the rotation model read the weights by them. For a pair, j is the player who might come in (or start), i one who goes out (or is
# missing), c a teammate who stays on the floor.
GLOSSARY = [
    ("subs-in-for rate", ["fill", "fills_missing", "filled_by_missing"],
     "how often j has checked in when i went to the bench with j available on it; when several change at once, each player coming in is shared "
     "among those going out by closeness of position; pulled toward the league's rate for players that many positions apart"),
    ("position match", ["near"], r"how close their listed positions are on PG, SG, SF, PF, C: 1 for the same spot, $\times e^{-0.2}$ a step"),
    ("time apart", ["apart"], "the share of j's minutes played without i on the floor"),
    ("plays behind", ["plays_less"], "how often i has played more minutes than j in a game they both played"),
    ("backup", ["edge", "depth_edge_starters", "depth_edge_other", "behind_missing"],
     "time apart × subs-in-for rate × plays behind: j seldom plays beside i, checks in for i, and plays less (the depth edge)"),
    ("shares the floor", ["lift"], "how much more j and c have been on the floor together than their minutes alone would give"),
    ("same spot", ["conflict"], "close positions, and seldom on the floor together"),
    ("two bigs, two guards", ["bigs", "guards", "two_bigs", "two_guards"], "both are bigs (PF, C), or both guards (PG, SG)"),
    ("recent minutes", ["minutes_short_48"], "minutes a game, weighted to the last two games (time constant 2), / 48"),
    ("minutes", ["minutes_long_48"], "minutes a game over a longer run (time constant 25 games), / 48"),
    ("starter rate", ["start_long_logit"], "how often the player starts (time constant 25 games), as log-odds"),
    ("plays when available", ["played_long"], "the share of the games the player was available for in which the player played"),
]
TERM = {n: term for term, names, _ in GLOSSARY for n in names} | dict(bigs="two bigs", two_bigs="two bigs", guards="two guards", two_guards="two guards")


def glossary() -> list[str]:
    """The glossary as a Markdown section."""
    out = ["## Glossary", "", "Basketball terms for the inputs, and the code names the weights are stored under. For a pair, j is the player who might "
           "come in (or start), i one who goes out (or is missing), c a teammate who stays on the floor.", "",
           "| term | code names | what it measures |", "|---|---|---|"]
    return out + [f"| {t} | {', '.join(f'`{n}`' for n in ns)} | {m} |" for t, ns, m in GLOSSARY] + [""]


def _entry(service: dict, artifacts: Path, numbers: dict) -> list[str]:
    """The section on the entry law in service; none before one is promoted."""
    from nba_depth_chart import entry as E
    if "entry" not in service:
        return []
    law = service["entry"]; here = artifacts / "entry" / law["version"]; d = json.loads((here / "entry.json").read_text())
    p = json.loads((here / "provenance.json").read_text()); s = p.get("settings", {}); code = p.get("code", {})
    out = ["## Who comes in: the entry law", "", "| | |", "|---|---|", f"| version | `{law['version']}` |", f"| in service since | {_when(law['promoted_at'])} |",
           f"| decided | {law.get('reason', '')} |", f"| weights | `artifacts/entry/{law['version']}/entry.json`, sha256 `{p.get('outputs', {}).get('entry.json', '?')}` |",
           f"| fitted | {_when(p['created_at'])}, code `{code.get('tree_sha256', '?')[:12]}` on commit `{(code.get('commit') or '?')[:7]}`"
           f"{' with uncommitted changes' if code.get('dirty') else ''}, with the walk of the chart `{s.get('chart', '?')}` |", "",
           "When the starters Out leave the five on court $C$ for the first time in a game, as many come in from the bench $B$, the available players who did "
           "not start and are not on court. Every set $I$ of $|\\text{Out}|$ players of $B$ comes in with probability", "",
           "```math", r"\begin{aligned}",
           r"P(\text{In} = I \mid \text{Out}, C, A) &= \frac{\exp \sum_{j \in I} s_j}{\sum_{I' \subseteq B,\ |I'| = |\text{Out}|} \exp \sum_{j \in I'} s_j} \\",
           r"s_j &= \sum_{i \in \text{Out}} w^\top x^{\text{leave}}_{ij} + \sum_{c \in C \setminus \text{Out}} w^\top x^{\text{stay}}_{jc} + w^\top x^{\text{own}}_j",
           r"\end{aligned}", "```", "",
           f"Its inputs are counted before the game by the walk of the chart above, with its numbers. The {len(E.NAMES)} weights are learned once, by "
           f"penalised maximum likelihood over every set that could have come in (ridge λ = {s.get('ridge', E.RIDGE)}), with `scipy.optimize.minimize`, {E.SOLVER}, "
           f"from zero with the exact gradient, from the {s.get('n_events', 0):,} times a starter left the court for the first time in a regulation "
           f"game of {s.get('fitted_to', '?')}; it {'converged' if s.get('converged') else 'did not report convergence'} in {s.get('steps', '?')} steps. "
           "Left out (counted over every season read): " + "; ".join(f"{v:,} {k}" for k, v in s.get("left_out", {}).items()) + ". "
           "`scripts/fit_entry.py` fits and stores a version; the nightly tables give, for each team's next game, every input, the three parts of s_j and "
           "the chance each player comes in when a starter of the most likely five leaves (`entries`); and, for every played game, the three parts as "
           "they stood before it (`history_replacements`, `history_own`).", ""]
    sc = p.get("scores", {})
    if sc:
        out += ["Log loss: the mean of −log P of the set that came in. The counted graph: the fill rates alone, shared out over the bench. The interval "
                "is for the difference, from 2,000 resamples of team-games.", "",
                "| scored on | events | log loss | set right | counted graph | its set right | difference | 90% interval |", "|---|---:|---:|---:|---:|---:|---:|---|"]
        out += [f"| {k} | {v['n_events']:,} | {v['log_loss']:.4f} | {100 * v['set_right']:.1f}% | {v['counted_log_loss']:.4f} | {100 * v['counted_set_right']:.1f}% | "
                f"{v['difference']:+.4f} | {v['interval_90'][0]:+.4f} to {v['interval_90'][1]:+.4f} |" for k, v in sc.items()] + [""]
    out += [f"### Learned parameters ({len(d['weights'])})", "", "| | name in entry.json | term | input | weight | exact |", "|---:|---|---|---|---:|---|"]
    out += [f"| {k + 1} | `{n}` | {TERM.get(n, '')} | {ENTRY_INPUTS.get(n, INPUTS.get(n, '')).format(**numbers)}{' (own)' if n in E.OWN else ''} | {v:+.3f} | `{exact(v)}` |"
            for k, (n, v) in enumerate(d["weights"].items())] + [""]
    return out


def _change(service: dict, artifacts: Path) -> list[str]:
    """The section on the every-change law in service; none before one is promoted."""
    from nba_depth_chart import change as K, entry as E
    if "change" not in service:
        return []
    law = service["change"]; here = artifacts / "change" / law["version"]; d = json.loads((here / "change.json").read_text())
    p = json.loads((here / "provenance.json").read_text()); s = p.get("settings", {}); code = p.get("code", {})
    ridge = s.get("ridge", K.RIDGE)
    out = ["## Who comes in at any change: the every-change law", "", "| | |", "|---|---|", f"| version | `{law['version']}` |",
           f"| in service since | {_when(law['promoted_at'])} |", f"| decided | {law.get('reason', '')} |",
           f"| weights | `artifacts/change/{law['version']}/change.json`, sha256 `{p.get('outputs', {}).get('change.json', '?')}` |",
           f"| fitted | {_when(p['created_at'])}, code `{code.get('tree_sha256', '?')[:12]}` on commit `{(code.get('commit') or '?')[:7]}`"
           f"{' with uncommitted changes' if code.get('dirty') else ''}, with the walk of the chart `{s.get('chart', '?')}` |", "",
           "At every change in regulation, the set Out leaves the five on court $C$ and as many come in from the bench $B$: every available player "
           "off the court, starters who have left included, less those disqualified. Every set $I$ of $|\\text{Out}|$ players of $B$ comes in with probability", "",
           "```math", r"\begin{aligned}",
           r"P(\text{In} = I \mid \text{Out}, C, B, \text{the game so far}) &= \frac{\exp S(I)}{\sum_{I' \subseteq B,\ |I'| = |\text{Out}|} \exp S(I')} \\",
           r"S(I) &= \sum_{j \in I} s_j + \sum_{j < j' \in I} q_{jj'}^\top \Bigl(v + \sum_{r \in R} v_r\Bigr) \\",
           r"s_j &= x_j^\top \Bigl(w + \sum_{r \in R} w_r + \text{started}_j\, u\Bigr)",
           r"\end{aligned}", "```", "",
           f"In this section $x_j$ is bench player $j$'s {len(K.BASE)} inputs (not the chart's $x_{{ik}}$): the entry law's {len(E.NAMES)}, counted before the game, {len(K.GAME)} of the game so far, "
           f"{len(K.FOUL)} of his fouls and {len(K.MARGIN)} of the score. $R$ is the set of regimes the change is of, read from what is known at the change: "
           "`first` (a starter leaves the court for the first time, not at the start of a period), `ps` (the start of a period), `bench` (only players "
           "who did not start leave) and `both` (starters and players who did not start leave together). $w$ and $v$ are shared; each regime has its "
           "copies $w_r$ and $v_r$; $u$ is a copy for a bench player who started the game. $q_{jj'}$ is the stay inputs between two who come in "
           "together (lift, conflict, two bigs, two guards). Definitions: the specification, \"Who comes in during a game\", and `change.py`.", "",
           f"The {len(K.NAMES)} weights are learned once, by penalised maximum likelihood over every set that could have come in (ridge λ = "
           f"{ridge[0]} on the shared weights and {ridge[1]} on the copies), with `scipy.optimize.minimize`, L-BFGS-B, from zero with the exact gradient, "
           f"from the {s.get('n_events', 0):,} changes of {s.get('fitted_to', '?')}; it {'converged' if s.get('converged') else 'did not report convergence'} "
           f"in {s.get('steps', '?')} steps. `scripts/fit_change.py` fits and stores a version. The nightly tables give its scores by block of weights "
           "(`leave_score_<b>`, `stay_score_<b>`, `own_score_<b>`, `together_score_<b>`), for every played game as they stood before it "
           "(`history_replacements`, `history_own`) and for each team's next game (`entries`): at a change a reader sums the blocks that hold, and "
           "counts the inputs of the game itself.", ""]
    sc = p.get("scores", {})
    rows = [(k, v) for k, v in sc.items() if "log_loss" in v]
    if rows:
        out += ["Log loss: the mean of −log P of the set that came in. Set right: the most likely set is the one that came in.", "",
                "| scored on | changes | log loss | set right |", "|---|---:|---:|---:|"]
        out += [f"| {k} | {v['n_events']:,} | {v['log_loss']:.4f} | {100 * v['set_right']:.1f}% |" for k, v in rows] + [""]
    out += [f"### Learned parameters ({len(d['weights'])})", "", "| | name in change.json | weight | exact |", "|---:|---|---:|---|"]
    out += [f"| {k + 1} | `{n}` | {v:+.3f} | `{exact(v)}` |" for k, (n, v) in enumerate(d["weights"].items())] + [""]
    return out


def _availability(d: dict) -> str:
    """Who counted as available in the chart's openings and tables."""
    out = d.get("constants", {}).get("dnp_reason_out", False)
    return ("A player was not available if the official inactive list named them or the box score marked them DND, NWT or INACTIVE"
            + (", or DNP for a reason other than the coach's decision (injury or illness, rest, suspension, personal reasons, a trade). "
               if out else "; a DNP for any reason counted as the coach's decision, so the player was available (the rule of the charts fitted before "
               "21 December 2026). ")
            + "Anyone who played was available (`games.rosters`, `dnp_reason_out` "
            + ("true" if out else "false") + ").")
BLOCKS = [("priority", "Priority θ_i: the player's own record, the same whoever else is available", C.PRIORITY),
          ("vacancy", "Vacancy v_i(A): who steps in for tonight's missing starters", C.VACANCY),
          ("opponent", "Opponent m_i(O): position and height against the opponent's projected starters", C.OPPONENT),
          ("pair", "Competition φ_ij: two players of one five, summed over the ten pairs", C.PAIR),
          ("five", "Five ψ(S): the five as a whole", C.FIVE)]                  # a chart fitted before 22 December 2026 has none


def exact(v: float) -> str:
    """The stored value to the last digit (the shortest text that reads back as the same number), with its sign."""
    return ("+" if v >= 0 else "") + repr(float(v))


def _when(stamp: str) -> str:
    return datetime.fromisoformat(stamp).strftime("%Y-%m-%d %H:%M UTC")


def _form(d: dict) -> str:
    """The call of ``chart.fit`` that fits the chart's form with this code: a weight of exactly zero is an input left out."""
    parts = []
    for part, names in (("priority", C.PRIORITY), ("vacancy", C.VACANCY), ("pair", C.PAIR_HISTORY), ("five", C.FIVE)):
        have = list(d.get(part, {}).items()); have = have[len(C.PAIR_ROLES):] if part == "pair" else have
        used = [k for k, v in have if v != 0.0]
        if used != names:
            parts.append("five=[]" if part == "five" and not used else
                         f"{part}=C.{'PAIR_HISTORY' if part == 'pair' else part.upper()}[:{len(used)}]" if used == names[:len(used)] else f"{part}={used}")
    return ", ".join(parts)


def _net_count(net: dict) -> int:
    """The weights of the player and the pair network, without a window's."""
    return sum(len(sum(v, [])) if v and isinstance(v[0], list) else len(v) for part in ("player", "pair") for v in net[part].values())


def _window_count(net: dict) -> int:
    """The weights of the window's layer and of its way into the pair network; 0 for a network that reads no window."""
    w = net.get("window")
    return sum(len(sum(v, [])) if v and isinstance(v[0], list) else len(v) for v in (w["U"], w["f"], w["Pe"])) if w else 0


def _chain(report: dict) -> list[dict]:
    """A fit's report, then those of the fits it started from (``start``), the first fit last."""
    out = [report]
    while isinstance(out[-1].get("start"), dict):
        out.append(out[-1]["start"])
    return out


ROLE_INPUTS = {"PG": "1 if he is listed as a point guard", "SG": "1 if listed as a shooting guard", "SF": "1 if listed as a small forward",
               "PF": "1 if listed as a power forward", "C": "1 if listed as a center", "height": "height, scaled"}


def _scaling(net: dict) -> list[str]:
    """The table of the networks' scaling numbers."""
    return (["| | input | meaning | mean | scale |", "|---:|---|---|---|---|"]
            + [f"| {k + 1} | `{x}` | {INPUTS.get(x, ROLE_INPUTS.get(x, ''))} | `{exact(m)}` | `{exact(sc)}` |"
               for k, (x, m, sc) in enumerate(zip(net["inputs"], net["mean"], net["scale"]))] + [""])


def _networks(net: dict, level: int = 3, where: str = "net", scaling: bool = True) -> list[str]:
    """The networks' weights and scaling, every number to the last digit. ``level``: of its heading; ``where``: the key of ``chart.json``
    that holds them; ``scaling``: with the table of scaling numbers (an ensemble's members share one, given once)."""
    W, P = net["player"]["W"], net["pair"]["P"]; line = lambda v: " ".join(exact(x) for x in v)                  # noqa: E731
    out = [f"{'#' * level} Networks ({_net_count(net) + _window_count(net):,})", "",
           f"In `chart.json` under `{where}`; the symbols are those of \"What it computes\"."
           + (" The scaling of $\\mathbf r_j$: `mean` is $\\boldsymbol\\mu_r$ and `scale` is $\\boldsymbol\\sigma_r$:" if scaling else ""), ""]
    out += _scaling(net) if scaling else []
    top = max(abs(x) for x in net["player"]["a"]); part = top * len(net["player"]["a"])
    out += [f"The penalty has taken the player network's output weights $\\mathbf a^{{(1)}}$ to at most {top:.1g} in size, so its part of a player's score is under "
            f"{part:.1g}: it adds nothing, and the gain over the linear chart is the pair network's.", ""] if part < 1e-6 else []
    out += [f"**Player network** ({len(W)} inputs, {len(W[0])} hidden units). `player.W` is $\\mathbf W^{{(1)\\top}}$: a row for each input and a number "
            "for each hidden unit. Then `player.b` $= \\mathbf b^{(1)}$ and `player.a` $= \\mathbf a^{(1)}$:",
            "", "```text"]
    out += [f"{r:<30} {line(v)}" for r, v in zip(net["inputs"], W)] + [f"{'b':<30} {line(net['player']['b'])}", f"{'a':<30} {line(net['player']['a'])}", "```", ""]
    names = [f"sum {x}" for x in net["inputs"]] + [f"product {x}" for x in net["inputs"]] + list(net["pair_inputs"])
    assert len(names) == len(P)
    out += [f"**Pair network** ({len(P)} inputs: the sum and the product of the two players' scaled inputs, then the pair's history; {len(P[0])} hidden "
            "units). `pair.P` is $\\mathbf W^{(2)\\top}$, a row for each input; then `pair.e` $= \\mathbf b^{(2)}$ and `pair.c` $= \\mathbf a^{(2)}$:", "", "```text"]
    out += [f"{r:<34} {line(v)}" for r, v in zip(names, P)] + [f"{'e':<34} {line(net['pair']['e'])}", f"{'c':<34} {line(net['pair']['c'])}", "```", ""]
    w = net.get("window")
    if w:
        U, Pe = w["U"], w["Pe"]; h = len(w["f"]); rows = [f"{e}_{k + 1}" for k in range(w["games"]) for e in w["entries"]]; assert len(rows) == len(U)
        out += [f"**The window's layer** ({len(U)} inputs: for each of the team's last {w['games']} games, game 1 the oldest, "
                + ", ".join(f"`{e}`" for e in w["entries"]) + f"; {h} hidden units). `window.U` is $\\mathbf U^\\top$: a row for each entry of $\\mathbf s_j$ and a "
                "number for each hidden unit. Then `window.f` $= \\mathbf f$:", "", "```text"]
        out += [f"{r:<34} {line(v)}" for r, v in zip(rows, U)] + [f"{'f':<34} {line(w['f'])}", "```", ""]
        names = [f"sum g{k + 1}" for k in range(h)] + [f"product g{k + 1}" for k in range(h)]; assert len(names) == len(Pe)
        out += [f"`window.Pe` is $\\mathbf W^{{(e)\\top}}$: a row for each of its {len(Pe)} inputs (the sums $\\mathbf g_i + \\mathbf g_j$, then the products "
                "$\\mathbf g_i \\odot \\mathbf g_j$) and a number for each hidden unit of the pair network:", "", "```text"]
        out += [f"{r:<34} {line(v)}" for r, v in zip(names, Pe)] + ["```", ""]
    return out


def _blocks(one: dict, numbers: dict, level: int = 3, opponent_mean: list | None = None) -> list[str]:
    """The linear weights of a chart, or of one member of an ensemble, block by block; with δ̄ after the opponent's block when given."""
    out = []
    for block, title, names in BLOCKS:
        have = one.get(block, {}); assert list(have) == names[:len(have)], f"{block}: {list(have)}"
        if block == "five" and not have:
            continue
        out += [f"{'#' * level} {title} ({len(have)})", "", "| | name in chart.json | input | weight | exact |", "|---:|---|---|---:|---|"]
        out += [f"| {k + 1} | `{n}` | {INPUTS.get(n, '').format(**numbers)} | {v:+.3f} | `{exact(v)}` |" for k, (n, v) in enumerate(have.items())] + [""]
        if block == "opponent" and opponent_mean is not None:
            out += _opponent_mean(opponent_mean)
    return out


def _opponent_mean(values: list) -> list[str]:
    return (["δ̄ (`opponent_mean`):", "", "| | of | value | exact |", "|---:|---|---:|---|"]
            + [f"| {k + 1} | {n} | {v:.4f} | `{exact(v)}` |" for k, (n, v) in enumerate(zip(["guards", "bigs", "height"], values))] + [""])


def _fit_cells(r: dict) -> str:
    """Three cells of the members' table for one fit's report: its steps, whether it converged, its penalised loss per opening."""
    if "steps" not in r or "mean_loss" not in r:
        return " | | "
    how = "yes" if r.get("converged") else "no: stopped at the limit of steps" if r["steps"] == r.get("maxiter") else "no"
    return f"{r['steps']:,} | {how} | {r['mean_loss']:.7f}"


def _numbers(d: dict) -> dict:
    """The numbers the chart was fitted with: those it was saved with, and the code's for the rest."""
    return {**CONSTANTS, **{k: v for k, v in d.get("constants", {}).items() if k != "dnp_reason_out"}}


def _reproduce(d: dict, version: str, last: int | None, maxiter: int) -> list[str]:
    """The lines of Python that fit the chart again."""
    rule = bool(d.get("constants", {}).get("dnp_reason_out")); own = _numbers(d) != CONSTANTS; end = f"{last + 1 if last else '?'}-07-01"
    fit = [f"[o for o in ops if o.season <= {last}]", _form(d), "constants=k" if own else "", f"maxiter={maxiter}" if maxiter != C.SOLVER_OPTIONS["maxiter"] else ""]
    walk = ", ".join(x for x in ("dnp_reason_out=True" if rule else "", "constants=k" if own else "") if x)
    return (["```python", "from nba_depth_chart import chart as C", "from nba_depth_chart.build import Inputs"]
            + ([f"k = C.Chart.load(\"artifacts/chart/{version}/chart.json\").constants          # the chart's own numbers"] if own else [])
            + [f"rows, _ = Inputs.read(\"{end}\").walk({walk}); ops = C.openings(rows{', k' if own else ''})",
               f"chart = C.fit({', '.join(x for x in fit if x)})"]
            + ([f"from nba_depth_chart import net; chart = net.fit({fit[0]}, chart)"] if d.get("net") else []) + ["```"])


def document(version: str | None = None, artifacts: Path = ARTIFACTS) -> str:
    """The Markdown of the document, for the version in service or the one named."""
    service = json.loads((artifacts / "IN_SERVICE.json").read_text()); version = version or service["version"]; here = artifacts / "chart" / version
    d = json.loads((here / "chart.json").read_text()); p = json.loads((here / "provenance.json").read_text()); s = p.get("settings", {})
    members = d.get("members") or []; K = len(members); one = members[0] if members else d            # an ensemble's members have one form: the first stands for it
    n_weights = sum(len(one.get(b, {})) for b, _, _ in BLOCKS); fitted = s.get("fitted_to", "?"); last = int(re.findall(r"\d{4}-(\d{2})", fitted)[-1]) + 2000 if fitted != "?" else None
    net = one.get("net"); win = (net or {}).get("window"); lin = s.get("start", s) if net else s                  # with networks, the linear fit they start from
    fits = [_chain(m.get("report", {})) for m in members]                      # each member's fits, the last one first: (the window's,) the networks', the linear chart's
    if members:
        lin = fits[0][-1] if len(fits[0]) > 1 else {}
    of_net = [f[-2] if len(f) > 1 else {} for f in fits]; of_win = [f[0] if win and len(f) > 2 else {} for f in fits]
    seeds = s.get("seeds") or d.get("report", {}).get("seeds") or list(range(K))
    numbers = _numbers(d); solver = {**C.SOLVER_OPTIONS, "maxiter": lin.get("maxiter", C.SOLVER_OPTIONS["maxiter"])}
    live = version == service["version"]; code = p.get("code", {}); env = p.get("environment", {})
    out = ["# The production model", "",
           f"{'The depth chart in service' if live else 'A fitted chart, not in service'}: what it computes, how it was trained, and every learned parameter "
           "to the last digit. Written by `scripts/describe.py` from `artifacts/IN_SERVICE.json` and the version's `chart.json` and `provenance.json`; "
           "`scripts/promote.py` writes it again when the chart in service changes, so do not edit it by hand. Definitions are in the specification, "
           "`docs/depth_chart.pdf` (source `docs/depth_chart.tex`); how the inputs were chosen is in `docs/method.md`.", "",
           "## In service" if live else "## Version", "", "| | |", "|---|---|", f"| version | `{version}` |"]
    if live:
        out += [f"| in service since | {_when(service['promoted_at'])} |", f"| decided | {service.get('reason', '')} |"]
    else:
        out += [f"| in service | no: `{service['version']}` is |"]
    out += [f"| weights | `artifacts/chart/{version}/chart.json`, sha256 `{p.get('outputs', {}).get('chart.json', '?')}` |",
            f"| fitted | {_when(p['created_at'])}, code `{code.get('tree_sha256', '?')[:12]}` on commit `{(code.get('commit') or '?')[:7]}`"
            f"{' with uncommitted changes' if code.get('dirty') else ''} |",
            f"| environment | Python {env.get('python', '?')}; " + ", ".join(f"{k} {v}" for k, v in env.get("packages", {}).items()) + " |", ""]
    earlier = [h for h in service.get("history", []) if h["version"] != version and h.get("output", "chart") == "chart"]
    if live and earlier:
        out += ["Charts in service before it:", "", "| version | in service from | reason |", "|---|---|---|"]
        out += [f"| `{h['version']}` | {_when(h['promoted_at'])} | {h.get('reason', '')} |" for h in earlier] + [""]
    sizes = {b: len(one.get(b, {})) for b, _, _ in BLOCKS}; law = r"P_k(S \mid A, O)" if members else r"P(S \mid A, O)"
    out += ["## What it computes", ""]
    out += [f"The chart is an ensemble of {K} members. Each member is a law of its own, of one form with its own weights, and the chart's probability of a five is "
            "the mean of theirs:", "", "```math", rf"P(S \mid A, O) = \frac{{1}}{{{K}}} \sum_{{k=1}}^{{{K}}} P_k(S \mid A, O)", "```", "",
            "A player's chance to start is then the mean of his chances under the members. In member $k$'s law, for a team's available players $A$ and its "
            "opponent $O$, every five $S \\subseteq A$ starts with probability", ""] if members else [
            "For a team's available players $A$ and its opponent $O$, every five $S \\subseteq A$ starts with probability", ""]
    out += ["```math", r"\begin{aligned}", (law + r" &= \frac{\exp\bigl(u(S) + \nu(S)\bigr)}{\sum_{B \subseteq A,\ |B| = 5} \exp\bigl(u(B) + \nu(B)\bigr)} \\" if net else
                                       law + r" &= \frac{\exp u(S)}{\sum_{B \subseteq A,\ |B| = 5} \exp u(B)} \\"),
            r"u(S) &= \sum_{i \in S} \bigl[\theta_i + v_i(A) + m_i(O)\bigr] + \sum_{i < j \in S} \phi_{ij}" + (r" + \psi(S)" if sizes["five"] else "")
            + (r" \\" if net else ""),
            *([r"\nu(S) &= \textstyle\sum_{j \in S} \nu_1(j) + \sum_{i < j \in S} \nu_2(i, j)"] if net else []),
            r"\end{aligned}", "```", "", "```math", r"\begin{aligned}",
            r"\theta_i &= \textstyle\sum_k w^{\text{priority}}_k\, x_{ik} && \text{" + f"{sizes['priority']}" + r" inputs} \\",
            r"v_i(A) &= \textstyle\sum_k w^{\text{vacancy}}_k\, z_{ik}(A) && \text{" + f"{sizes['vacancy']}" + r" inputs} \\",
            r"m_i(O) &= \textstyle\sum_k w^{\text{opponent}}_k\, b_{ik}\, (\delta_{O,k} - \bar\delta_k) && \text{" + f"{sizes['opponent']}" + r" inputs} \\",
            r"\phi_{ij} &= \textstyle\sum_k w^{\text{pair}}_k\, c_{ijk} && \text{" + f"{sizes['pair']}" + r" inputs}" + (r" \\" if sizes["five"] else "")]
    out += [r"\psi(S) &= \textstyle\sum_k w^{\text{five}}_k\, f_k(S) && \text{" + f"{sizes['five']}" + r" inputs}" + (r" \\" if net else "")] if sizes["five"] else []
    out += [r"\nu_1(j) &= \mathbf a^{(1)\top} \tanh\bigl(\mathbf W^{(1)} \tilde{\mathbf r}_j + \mathbf b^{(1)}\bigr) && \text{the player network} \\",
            r"\nu_2(i, j) &= \mathbf a^{(2)\top} \tanh\bigl(\mathbf W^{(2)} [\,\tilde{\mathbf r}_i + \tilde{\mathbf r}_j;\ \tilde{\mathbf r}_i \odot \tilde{\mathbf r}_j;\ "
            r"c^{\mathrm H}_{ij}\,]" + (r" + \mathbf W^{(e)} [\,\mathbf g_i + \mathbf g_j;\ \mathbf g_i \odot \mathbf g_j\,]" if win else "")
            + r" + \mathbf b^{(2)}\bigr) && \text{the pair network}" + (r" \\" if win else ""),
            *([r"\mathbf g_j &= \tanh\bigl(\mathbf U\, \mathbf s_j + \mathbf f\bigr) && \text{the window's layer}"] if win else [])] if net else []
    out += [r"\end{aligned}", "```"]
    out += ["", "Every five is counted, so none is approximated away, and a five with an unavailable player has probability zero. A player's chance to "
            "start is the sum of the probabilities of the fives that hold him; the chances of the available players add up to five. Only "
            "differences between players count: there is no intercept. $b_i$ is (guard, big, height) of player $i$ and $\\delta_O$ the same of the opponent's "
            "available players, weighted by their long start rates. With no opponent known (the forecasts before a team's next game) $m_i$ is left out."
            + (" $\\psi(S)$ scores the five as a whole: its make-up of guards and bigs, how far its height is from that of the team's last five, and how "
               "often it started the season's earlier games." if sizes["five"] else "")
            + (" $\\nu$ is a learned energy beside the linear one $u$ (`net.py`)." if net else ""), ""]
    if net:
        n, h1, h2, nq = len(net["inputs"]), len(net["player"]["a"]), len(net["pair"]["c"]), len(net["pair_inputs"])
        out += ["The networks' symbols:", "",
                f"- $\\mathbf r_j = (x_j, z_j(A), \\mathbf 1_{{k_j}}, h_j)$: player $j$'s {n} inputs. $x_j$ and $z_j(A)$ are his priority and vacancy inputs "
                "(the vectors of $x_{ik}$ and $z_{ik}(A)$ above), $\\mathbf 1_{k_j}$ is 1 at his listed position step (guard, guard-forward, forward, "
                "forward-center, center) and 0 elsewhere, and $h_j$ is his height, scaled (0 with no listed height).",
                "- $\\tilde{\\mathbf r}_j = (\\mathbf r_j - \\boldsymbol\\mu_r) \\oslash \\boldsymbol\\sigma_r$: the inputs scaled entry by entry by their mean "
                "and standard deviation over the available players of the fitted openings (computed once before the fit, not fitted; the table below).",
                f"- $c^{{\\mathrm H}}_{{ij}}$: the last {nq} of the pair inputs $c_{{ijk}}$, the pair's own history "
                f"({', '.join(f'`{x}`' for x in net['pair_inputs'])}), unscaled.",
                f"- $[\\,\\cdot\\,;\\cdot\\,;\\cdot\\,]$ stacks vectors into one, here of {n} + {n} + {nq} = {2 * n + nq} entries; $\\odot$ and $\\oslash$ "
                "multiply and divide entry by entry; $\\tanh$ acts on each entry.",
                f"- The weights, (1) for the player network and (2) for the pair network: $\\mathbf W^{{(1)}}$ is {h1} × {n} and $\\mathbf b^{{(1)}}, \\mathbf a^{{(1)}}$ "
                f"have {h1} entries ({h1} hidden units); $\\mathbf W^{{(2)}}$ is {h2} × {2 * n + nq} and $\\mathbf b^{{(2)}}, \\mathbf a^{{(2)}}$ have {h2}. "
                "The bold $\\mathbf b$ are not the builds $b_i$.",
                *([f"- $\\mathbf s_j$: player $j$'s window, {len(win['U'])} numbers, not scaled. For each of the team's last {win['games']} games of the season before "
                   "tonight's, the oldest first: whether the box score or the inactive list of that game names him (`on_list`), whether it counts him out (`out`), "
                   "whether the box score marks him a starter (`started`), his minutes over 48 (`minutes_48`), "
                   f"$\\log(1 + \\text{{days from that game to tonight's}}) / \\log {WINDOW_DAYS:g}$ (`days`), and 1 for a slot the season has no game for "
                   "(`missing`; the slot's other entries are then 0). It is counted from the box score and the inactive list (`history.window`) and does not "
                   "depend on who is available tonight.",
                   f"- $\\mathbf g_j = \\tanh(\\mathbf U \\mathbf s_j + \\mathbf f)$: the window's layer, {len(win['f'])} numbers a player, which the pair network's "
                   f"units read by sum and product beside $\\tilde{{\\mathbf r}}$. $\\mathbf U$ is {len(win['f'])} × {len(win['U'])}, $\\mathbf f$ has {len(win['f'])} "
                   f"entries and $\\mathbf W^{{(e)}}$ is {h2} × {len(win['Pe'])}. $\\nu_1$ does not read the window."] if win else []), "",
                "$\\nu_2$ is symmetric in $i$ and $j$; no player, pair or team has a weight of its own. $\\nu_1(j)$ is added to player $j$'s own term, so it "
                "also counts in the cut of a long list below; $\\nu_2$ is added to each five's energy.", ""]
    graph = ("who has come in for whom during games and who started more often when another was out"
             + (", who stands behind whom, conflict and lift" if sizes["pair"] > 3 else ""))
    out += [f"Only the weights{', the networks' if net else ''} and δ̄ are learned from data, once, and every team, player and pair shares them. The inputs are counted, not learned: "
            + (f"each player's record and the edges of the team's replacement graph ({graph}) are" if sizes["vacancy"] else "each player's record is")
            + " computed again before every game from the earlier games, with the fixed numbers below. No player or pair has a parameter of its own.", "",
            "## How it was trained", "",
            f"1. **Openings.** Every regular-season team-game of {fitted} whose rotation is known in every second and that had five starters: "
            f"{s.get('n_openings', '?'):,}. For each, the inputs of every available player as they stood before the game, and the five that started. The inputs "
            "come from one walk through the games in date order; all rows of a date are written before any result of that date is read. "
            + _availability(d),
            f"2. **Objective.** All {n_weights} weights at once, by penalised maximum likelihood: minimise Σ_g −log P(S_g | A_g, O_g) + (λ/2)‖w‖², "
            f"λ = {s.get('ridge', C.RIDGE)}. The likelihood is exact (every five of every available set) and convex, so the optimum is unique.",
            f"3. **Solver.** `scipy.optimize.minimize`, {C.SOLVER}, from w = 0 with the exact gradient; "
            + ", ".join(f"{k} {v}" for k, v in solver.items())
            + (" (the settings in `chart.py`)" if solver == C.SOLVER_OPTIONS else " (the settings in `chart.py`, with the most steps of the form in `scripts/fit.py`)")
            + "; the objective is divided by the number of openings. "
            f"{'It converged' if lin.get('converged') else 'It did not report convergence'}{' in ' + format(lin['steps'], ',') + ' steps' if 'steps' in lin else ''}: "
            f"the penalised loss per opening at the optimum is {lin.get('mean_loss', float('nan')):.7f}.",
            *([f"**Networks.** From that chart, its linear weights and the networks' {_net_count(net):,} weights at once, by the same exact likelihood (`net.fit`): "
               "$\\mathbf a^{(1)}, \\mathbf a^{(2)}, \\mathbf b^{(1)}, \\mathbf b^{(2)}$ start at zero, so $\\nu = 0$ and the fit starts at the chart above, and the "
               "entries of $\\mathbf W^{(1)}, \\mathbf W^{(2)}$ are drawn with seed 0 from normals of mean zero and standard deviation one over the square root of "
               f"the number of inputs. The objective adds $(\\lambda_\\nu/2)\\|\\vartheta\\|^2$ over the networks' weights $\\vartheta$, "
               f"$\\lambda_\\nu$ = {s.get('penalty', '?')}, to that of step 2. The inputs are scaled "
               "by the mean and standard deviation of the fitted openings' available players (not iterated). The solver stops at "
               f"{s.get('maxiter', '?'):,} steps, the form chosen and confirmed: {'it converged' if s.get('converged') else 'it had not converged there'}, "
               f"after {s.get('steps', '?'):,} steps, at a penalised loss per opening of {s.get('mean_loss', float('nan')):.7f}. Chosen and confirmed as in "
               "`docs/literature_ideas.md`, idea 7."] if net and not members else []),
            *([f"**Networks, {K} times.** From that chart, {K} fits of its linear weights and the networks' {_net_count(net):,} weights at once, by the same exact "
               "likelihood (`net.fit`). The fits are alike but for the seed (" + ", ".join(str(x) for x in seeds) + ") that draws the entries of "
               "$\\mathbf W^{(1)}, \\mathbf W^{(2)}$ from normals of mean zero and standard deviation one over the square root of the number of inputs. "
               "$\\mathbf a^{(1)}, \\mathbf a^{(2)}, \\mathbf b^{(1)}, \\mathbf b^{(2)}$ start at zero, so $\\nu = 0$ and every fit starts at the chart above. The "
               "objective adds $(\\lambda_\\nu/2)\\|\\vartheta\\|^2$ over the networks' weights $\\vartheta$, "
               f"$\\lambda_\\nu$ = {of_net[0].get('penalty', s.get('net', {}).get('penalty', '?'))}, to that of step 2. The inputs are scaled by the mean and "
               "standard deviation of the fitted openings' available players (not iterated). The solver stops at "
               f"{of_net[0].get('maxiter', s.get('net', {}).get('steps', '?')):,} steps; each fit's steps and loss are in the table after this list. Chosen and "
               "confirmed as in `docs/literature_ideas.md`, ideas 7 and 10."] if members else []),
            *([f"**The window.** From each of those fits, all its weights and the window's {_window_count(net):,} at once, by the same likelihood "
               "(`net.fit_window`). $\\mathbf W^{(e)}$ and $\\mathbf f$ start at zero, so each fit starts at the law it comes from, and the entries of $\\mathbf U$ "
               "are drawn with the member's seed from a normal of mean zero and standard deviation one over the square root of the window's length. The objective "
               "adds $(\\lambda_e/2)\\|\\vartheta_e\\|^2$ over the window's weights $\\vartheta_e$, "
               f"$\\lambda_e$ = {of_win[0].get('window_penalty', s.get('net', {}).get('window_penalty', '?'))}. The solver stops at "
               f"{of_win[0].get('maxiter', s.get('net', {}).get('steps', '?')):,} steps (the table after this list). Chosen and confirmed as in "
               "`docs/literature_ideas.md`, ideas 12 and 12b."] if members and win else []),
            "4. **Not iterated.** δ̄ (`opponent_mean`) is the mean over the fitted openings of a team's own projected build: guards, bigs and height of its "
            "available players, weighted by their long start rates. It centres the opponent term and is not penalised.",
            f"5. **Scored** once on the openings of {last}-{(last + 1) % 100:02d} (below). Later seasons are forecast and not scored." if last else "5. **Scored**: below.",
            ("6. **Reproduce.** With this repository's code, on the hub's tables as they were when it was fitted (their hashes are in the version's "
             "`provenance.json`; a later rebuild of the hub's files can change the openings):" if members else
             "6. **Reproduce.** The fit is deterministic: on 20 December 2026, refitting the forms of the stored charts of 19 and 20 December returned their "
             "weights exactly. With this repository's code:"), ""]
    at = out.index("## How it was trained") + 2; out[at:-1] = [f"{k + 1}. {re.sub(r'^[0-9]+[.] ', '', x)}" for k, x in enumerate(out[at:-1])]
    if members:
        first = s.get("start_version")
        out += ["```sh", f"python scripts/fit.py <new version> --form {'window_ensemble' if win else 'ensemble'}" + (f" --start {first}" if win and first else ""), "```", ""]
        out += [f"`{first}` is the stored ensemble whose members the window's fits start from (`--form ensemble`); without `--start` the ensemble is fitted first.", ""
                ] if win and first else []
        table = ["### The members' fits", "", "Each fit's steps, whether the solver reported convergence, and its penalised loss per opening at the end. `members[k]` is "
                "the member's place in `chart.json`.", "",
                "| member | seed | networks: steps | converged | loss |" + (" window: steps | converged | loss |" if win else ""), "|---|---:|---:|---|---:|" + ("---:|---|---:|" if win else "")]
        table += [f"| `members[{k}]` | {seeds[k] if k < len(seeds) else ''} | {_fit_cells(of_net[k])} |" + (f" {_fit_cells(of_win[k])} |" if win else "") for k in range(K)] + [""]
    else:
        out += _reproduce(d, version, last, solver["maxiter"]) + [""]; table = []
    out += [f"`scripts/fit.py <new version>` does the same for the full form of the code ({len(C.PRIORITY)} priority, {len(C.VACANCY)} vacancy, {len(C.PAIR)} "
            f"pair and {len(C.FIVE)} five inputs, with the numbers chosen on 22 December 2026), `--form pair_net` for it with the networks, `--form ensemble` and "
            "`--form window_ensemble` for five such fits averaged, without and with the window, and `--form recent_play`, `--form depth_edge` or `--plain` "
            "for the earlier forms; it scores the chart and stores it as a new version. "
            "`scripts/promote.py` puts a version in service, only when the user decides.", "", *table,
            "## Learned parameters", ""]
    tail = ("multiplies its input in the law above. The inputs overlap, so a weight is the effect of its input with the others held fixed. 'Exact' is the "
            "value stored in `chart.json`, to the last digit.")
    if members:
        per = n_weights + _net_count(net) + _window_count(net); same = all(m["net"]["mean"] == net["mean"] and m["net"]["scale"] == net["scale"] for m in members)
        shared = len(d["opponent_mean"]) + 2 * len(net["inputs"]) * (1 if same else K)
        out += [f"Each of the {K} members has {n_weights} linear weights and {_net_count(net) + _window_count(net):,} network weights"
                + (f" ({_window_count(net):,} of them the window's)" if win else "") + f": {per:,} a member, {K * per:,} in all. With the {len(d['opponent_mean'])} numbers "
                f"of δ̄ and the networks' {2 * len(net['inputs'])} scaling numbers" + (", which the members share" if same else " a member")
                + f", {K * per + shared:,} numbers are learned from the data. A linear weight " + tail, "",
                "### Shared by the members", ""] + _opponent_mean(d["opponent_mean"])
        out += ["The scaling of $\\mathbf r_j$ in every member's networks (`members[k].net`: `mean` is $\\boldsymbol\\mu_r$ and `scale` is $\\boldsymbol\\sigma_r$), the same "
                "numbers in each:", ""] + _scaling(net) if same else []
        for k, m in enumerate(members):
            out += [f"### Member {k} (`members[{k}]`" + (f", seed {seeds[k]}" if k < len(seeds) else "") + ")", ""]
            out += _blocks(m, numbers, 4) + _networks(m["net"], 4, f"members[{k}].net", scaling=not same)
    else:
        out += [(f"{n_weights} linear weights, the networks' {_net_count(net) + _window_count(net):,} weights, the {len(d['opponent_mean'])} numbers of δ̄ and the networks' "
                 f"{2 * len(net['inputs'])} scaling numbers: {n_weights + _net_count(net) + _window_count(net) + len(d['opponent_mean']) + 2 * len(net['inputs']):,} numbers learned from "
                 "the data. A linear weight " if net else
                 f"{n_weights} weights and the {len(d['opponent_mean'])} numbers of δ̄: {n_weights + len(d['opponent_mean'])} numbers learned from the data. A weight ") + tail, ""]
        out += _blocks(d, numbers, 3, d["opponent_mean"]) + (_networks(net) if net else [])
    consts = d.get("constants", {})
    out += ["## Fixed numbers (set, not learned)", ""]
    if consts:
        out += ["Saved with the weights under `constants`. The code computes the chart's inputs with these numbers, and with its own "
                "(`replacement.CONSTANTS`) for any the chart lacks. It refuses a chart with a number it does not know, or with another value of one "
                "that describes the data rather than the model (" + ", ".join(f"`{k}`" for k in FIXED) + "). `dnp_reason_out` says who was available.", "",
                "| name | value | meaning |", "|---|---|---|"]
        out += [f"| `{k}` | `{json.dumps(v)}` | {CONSTANT_MEANING.get(k, '').format(**numbers)} |" for k, v in consts.items()] + [""]
    else:
        out += ["This chart was saved without its constants (they were first saved on 20 December 2026); the code's are in `replacement.CONSTANTS`.", ""]
    from nba_depth_chart.games import DEFAULT_POSITION, POSITIONS
    from nba_depth_chart.history import PRIOR
    clock, fades, height = numbers["clock_games"], numbers["pair_fade"], numbers["height_in"]
    unsaved = [f"- The player's clock: time constants of {clock[1]:g} and {clock[0]:g} games; averages pulled toward the league's running mean with the weight of "
               f"{numbers['clock_prior_games']:g} games, and toward {PRIOR[0]:g} minutes, {PRIOR[1]:g} played and {PRIOR[2]:g} started before the league has any "
               "history (`history.py`)." if not {"clock_games", "clock_prior_games"} <= set(consts) else
               f"- The player's clock, before the league has any history: {PRIOR[0]:g} minutes, {PRIOR[1]:g} played and {PRIOR[2]:g} started (`history.py`)."]
    unsaved += [f"- The replacement history fades by {fades[0]:.2f} a team game (substitutions, time together, who plays longer, starts without) and by "
                f"{fades[1]:.2f} (places taken and the starts behind the gains), and is multiplied by {numbers['pair_season']} at a new season (`history.py`)."
                ] if not {"pair_fade", "pair_season"} <= set(consts) else []
    unsaved += [(f"- Height is scaled as (inches − {height[0]}) / {height[1]}; a" if "height_in" not in consts else "- A")
                + f" player with no listing is a small forward ({POSITIONS[DEFAULT_POSITION]}) (`games.py`).",
                f"- Ridge λ = {C.RIDGE}; a list longer than {C.MAX_ROSTER} is cut to its {C.MAX_ROSTER} best players" + (" by the members' mean score" if members else "")
                + " before the fives are counted, which happens only "
                "when the whole list is treated as available (`chart.py`).", ""]
    out += ["In the code, not saved with the weights (the values of the code that wrote this document):", ""] + unsaved
    scores = p.get("scores", {})
    if scores:
        out += ["## Scores", "", "Log loss: the mean of −log P of the five that started. Five right: the most likely five is the one that started. Starters right: "
                "starters of the most likely five who started.", "", "| openings | number | log loss | five right | starters right |", "|---|---:|---:|---:|---:|"]
        out += [f"| {k} | {v['n']:,} | {v['log_loss']:.4f} | {100 * v['five_right']:.1f}% | {v['starters_right']:.3f} |" for k, v in scores.items()] + [""]
    out += (_entry(service, artifacts, numbers) + _change(service, artifacts)) if live else []
    out += glossary()
    out += ["## Inputs read", "", "The hub's tables and files as `scripts/fit.py` read them, to fit and to score.", "", "| table or file | rows |", "|---|---:|"]
    out += [f"| `{x['name']}` | {x['rows']:,} |" if x.get("rows") is not None else f"| `{x['name']}` | |" for x in p.get("inputs", [])] + [""]
    return "\n".join(out)


def write(version: str | None = None, path: Path = DOC, artifacts: Path = ARTIFACTS) -> Path:
    Path(path).write_text(document(version, artifacts))
    return Path(path)
