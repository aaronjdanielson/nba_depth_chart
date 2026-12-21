"""The production model in one document, ``docs/production_model.md``: the chart in service, how it was trained, and every learned
parameter at full precision.

Everything in it is read from this repository: ``artifacts/IN_SERVICE.json`` and the version's ``chart.json`` and ``provenance.json``.
Nothing is read from the hub. ``scripts/promote.py`` writes it again whenever the chart in service changes; ``scripts/describe.py``
writes it on demand."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from nba_depth_chart import chart as C
from nba_depth_chart.provenance import REPO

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
    "lift": "log of (seconds together + 600) / (seconds together expected from their minutes + 600)",
}
CONSTANT_MEANING = {
    "league_fill": "r_d: the league's fill rate for two players 0 to 4 position steps apart (every substitution of 2018-19 to 2023-24)",
    "prior_openings": "openings of prior weight that pull a fill rate toward r_d",
    "prior_games": "games of prior weight in the starts gained",
    "positions": "the five listed positions, in order",
    "near_step": "the closeness of two positions falls by exp(−0.7) a step",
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
}
BLOCKS = [("priority", "Priority θ_i: the player's own record, the same whoever else is available", C.PRIORITY),
          ("vacancy", "Vacancy v_i(A): who steps in for tonight's missing starters", C.VACANCY),
          ("opponent", "Opponent m_i(O): position and height against the opponent's projected starters", C.OPPONENT),
          ("pair", "Competition φ_ij: two players of one five, summed over the ten pairs", C.PAIR)]


def exact(v: float) -> str:
    """The stored value to the last digit (the shortest text that reads back as the same number), with its sign."""
    return ("+" if v >= 0 else "") + repr(float(v))


def _when(stamp: str) -> str:
    return datetime.fromisoformat(stamp).strftime("%Y-%m-%d %H:%M UTC")


def _form(d: dict) -> str:
    """The call of ``chart.fit`` that fits the chart's form with this code: a weight of exactly zero is an input left out."""
    parts = []
    for part, names in (("priority", C.PRIORITY), ("vacancy", C.VACANCY), ("pair", C.PAIR_HISTORY)):
        have = list(d[part].items()); have = have[len(C.PAIR_ROLES):] if part == "pair" else have
        used = [k for k, v in have if v != 0.0]
        if used != names:
            parts.append(f"{part}=C.{'PAIR_HISTORY' if part == 'pair' else part.upper()}[:{len(used)}]" if used == names[:len(used)] else f"{part}={used}")
    return ", ".join(parts)


def document(version: str | None = None, artifacts: Path = ARTIFACTS) -> str:
    """The Markdown of the document, for the version in service or the one named."""
    service = json.loads((artifacts / "IN_SERVICE.json").read_text()); version = version or service["version"]; here = artifacts / "chart" / version
    d = json.loads((here / "chart.json").read_text()); p = json.loads((here / "provenance.json").read_text()); s = p.get("settings", {})
    n_weights = sum(len(d[b]) for b, _, _ in BLOCKS); fitted = s.get("fitted_to", "?"); last = int(re.findall(r"\d{4}-(\d{2})", fitted)[-1]) + 2000 if fitted != "?" else None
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
    earlier = [h for h in service.get("history", []) if h["version"] != version]
    if live and earlier:
        out += ["Charts in service before it:", "", "| version | in service from | reason |", "|---|---|---|"]
        out += [f"| `{h['version']}` | {_when(h['promoted_at'])} | {h.get('reason', '')} |" for h in earlier] + [""]
    sizes = {b: len(d[b]) for b, _, _ in BLOCKS}
    out += ["## What it computes", "",
            "For a team's available players A and its opponent O, every five S ⊆ A starts with probability", "",
            "    P(S | A, O) = exp u(S) / Σ_{B ⊆ A, |B| = 5} exp u(B)",
            "    u(S)        = Σ_{i ∈ S} [ θ_i + v_i(A) + m_i(O) ] + Σ_{i < j in S} φ_ij", "",
            f"    θ_i    = Σ_k w_priority[k] · x_ik                          {sizes['priority']} inputs",
            f"    v_i(A) = Σ_k w_vacancy[k] · z_ik(A)                        {sizes['vacancy']} inputs",
            f"    m_i(O) = Σ_k w_opponent[k] · b_ik · (δ_O[k] − δ̄[k])          {sizes['opponent']} inputs",
            f"    φ_ij   = Σ_k w_pair[k] · c_ijk                             {sizes['pair']} inputs", "",
            "Every five is counted, so none is approximated away, and a five with an unavailable player has probability zero. A player's chance to "
            "start is the sum of the probabilities of the fives that hold them; the chances of the available players add up to five. Only "
            "differences between players count: there is no intercept. b_i is (guard, big, height) of player i and δ_O the same of the opponent's "
            "available players, weighted by their long start rates. With no opponent known (the forecasts before a team's next game) m_i is left out.", "",
            "## How it was trained", "",
            f"1. **Openings.** Every regular-season team-game of {fitted} whose rotation is known in every second and that had five starters: "
            f"{s.get('n_openings', '?'):,}. For each, the inputs of every available player as they stood before the game, and the five that started. The inputs "
            "come from one walk through the games in date order; all rows of a date are written before any result of that date is read.",
            f"2. **Objective.** All {n_weights} weights at once, by penalised maximum likelihood: minimise Σ_g −log P(S_g | A_g, O_g) + (λ/2)‖w‖², "
            f"λ = {s.get('ridge', C.RIDGE)}. The likelihood is exact (every five of every available set) and convex, so the optimum is unique.",
            f"3. **Solver.** `scipy.optimize.minimize`, {C.SOLVER}, from w = 0 with the exact gradient; "
            + ", ".join(f"{k} {v}" for k, v in C.SOLVER_OPTIONS.items()) + " (the settings in `chart.py`); the objective is divided by the number of openings. "
            f"{'It converged' if s.get('converged') else 'It did not report convergence'}: the penalised loss per opening at the optimum is {s.get('mean_loss', float('nan')):.7f}.",
            "4. **Not iterated.** δ̄ (`opponent_mean`) is the mean over the fitted openings of a team's own projected build: guards, bigs and height of its "
            "available players, weighted by their long start rates. It centres the opponent term and is not penalised.",
            f"5. **Scored** once on the openings of {last}-{(last + 1) % 100:02d} (below). Later seasons are forecast and not scored." if last else "5. **Scored**: below.",
            "6. **Reproduce.** The fit is deterministic: on 20 December 2026, refitting the forms of the stored charts of 19 and 20 December returned their "
            "weights exactly. With this repository's code:", "",
            "```python", "from nba_depth_chart import chart as C", "from nba_depth_chart.build import Inputs",
            f"rows, _ = Inputs.read(\"{last + 1 if last else '?'}-07-01\").walk(); ops = C.openings(rows)",
            f"chart = C.fit([o for o in ops if o.season <= {last}]{', ' + _form(d) if _form(d) else ''})",
            "```", "",
            f"`scripts/fit.py <new version>` does the same for the full form of the code ({len(C.PRIORITY)} priority, {len(C.VACANCY)} vacancy and {len(C.PAIR)} "
            "pair inputs), scores it and stores it as a new version; `scripts/promote.py` puts a version in service, only when the user decides.", "",
            "## Learned parameters", "",
            f"{n_weights} weights and the {len(d['opponent_mean'])} numbers of δ̄: {n_weights + len(d['opponent_mean'])} numbers learned from the data. A weight "
            "multiplies its input in the law above. The inputs overlap, so a weight is the effect of its input with the others held fixed. 'Exact' is the "
            "value stored in `chart.json`, to the last digit.", ""]
    for block, title, names in BLOCKS:
        have = d[block]; assert list(have) == names[:len(have)], f"{block}: {list(have)}"
        out += [f"### {title} ({len(have)})", "", "| | name in chart.json | input | weight | exact |", "|---:|---|---|---:|---|"]
        out += [f"| {k + 1} | `{n}` | {INPUTS.get(n, '')} | {v:+.3f} | `{exact(v)}` |" for k, (n, v) in enumerate(have.items())] + [""]
        if block == "opponent":
            out += ["δ̄ (`opponent_mean`):", "", "| | of | value | exact |", "|---:|---|---:|---|"]
            out += [f"| {k + 1} | {n} | {v:.4f} | `{exact(v)}` |" for k, (n, v) in enumerate(zip(["guards", "bigs", "height"], d["opponent_mean"]))] + [""]
    consts = d.get("constants", {})
    out += ["## Fixed numbers (set, not learned)", ""]
    if consts:
        out += ["Saved with the weights under `constants`; the code refuses the chart if one of them differs from its own.", "", "| name | value | meaning |", "|---|---|---|"]
        out += [f"| `{k}` | `{json.dumps(v)}` | {CONSTANT_MEANING.get(k, '')} |" for k, v in consts.items()] + [""]
    else:
        out += ["This chart was saved without its constants (they were first saved on 20 December 2026); the code's are in `replacement.CONSTANTS`.", ""]
    from nba_depth_chart.games import DEFAULT_POSITION, HEIGHT_IN, POSITIONS
    from nba_depth_chart.history import FAST, PAIR_SEASON, PRIOR, PRIOR_GAMES, SLOW, TAU_LONG, TAU_SHORT
    out += ["In the code, not saved with the weights (the values of the code that wrote this document):", "",
            f"- The player's clock: time constants of {TAU_LONG:g} and {TAU_SHORT:g} games; averages pulled toward the league's running mean with the weight of "
            f"{PRIOR_GAMES:g} games, and toward {PRIOR[0]:g} minutes, {PRIOR[1]:g} played and {PRIOR[2]:g} started before the league has any history (`history.py`).",
            f"- The replacement history fades by {SLOW:.2f} a team game (substitutions, time together, who plays longer, starts without) and by {FAST:.2f} (places "
            f"taken and the starts behind the gains), and is multiplied by {PAIR_SEASON} at a new season (`history.py`).",
            f"- Height is scaled as (inches − {HEIGHT_IN[0]}) / {HEIGHT_IN[1]}; a player with no listing is a small forward ({POSITIONS[DEFAULT_POSITION]}) (`games.py`).",
            f"- Ridge λ = {C.RIDGE}; a list longer than {C.MAX_ROSTER} is cut to its {C.MAX_ROSTER} best players before the fives are counted, which happens only "
            "when the whole list is treated as available (`chart.py`).", ""]
    scores = p.get("scores", {})
    if scores:
        out += ["## Scores", "", "Log loss: the mean of −log P of the five that started. Five right: the most likely five is the one that started. Starters right: "
                "starters of the most likely five who started.", "", "| openings | number | log loss | five right | starters right |", "|---|---:|---:|---:|---:|"]
        out += [f"| {k} | {v['n']:,} | {v['log_loss']:.4f} | {100 * v['five_right']:.1f}% | {v['starters_right']:.3f} |" for k, v in scores.items()] + [""]
    out += ["## Inputs read", "", "The hub's tables and files as `scripts/fit.py` read them, to fit and to score.", "", "| table or file | rows |", "|---|---:|"]
    out += [f"| `{x['name']}` | {x['rows']:,} |" if x.get("rows") is not None else f"| `{x['name']}` | |" for x in p.get("inputs", [])] + [""]
    return "\n".join(out)


def write(version: str | None = None, path: Path = DOC, artifacts: Path = ARTIFACTS) -> Path:
    Path(path).write_text(document(version, artifacts))
    return Path(path)
