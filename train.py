"""Fit pre-stage models and write matchup matrices consumable by both scoring tools."""

import argparse
import json
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np

from lineup_net import Lineups, build, train
from temporal_features import CURRENT_MAPS, Series, map_key, team_key
from window_elo import window_forecasts


def read_series(path):
    matches = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            first, second = (team_key(row[k]) for k in ("first", "second"))
            maps = tuple((map_key(m), w) for m, w in row.get("maps", []))
            if (not first or not second or first == second or row["id"] in seen or
                    row["best_of"] not in (1, 3, 5) or row["won"] not in (0, 1) or
                    any(w not in (0, 1) for _, w in maps)):
                raise ValueError(f"Invalid historical series {row['id']}")
            seen.add(row["id"])
            matches.append(Series("history:" + str(row["id"]), date.fromisoformat(row["date"]), "",
                                  first, second, row["best_of"], row["won"], maps))
    return sorted(matches, key=lambda s: (s.day, s.key))


def forecast(args):
    stage = json.loads(args.stage.read_text(encoding="utf-8-sig"))
    teams = stage["seeds"]
    if len(teams) != 16 or len({team_key(t) for t in teams}) != 16:
        raise ValueError("Supply 16 distinct seeds")
    day = date.fromisoformat(stage["date"])
    all_bo3 = stage.get("all_bo3", False)
    if type(all_bo3) is not bool:
        raise ValueError("all_bo3 must be a boolean")
    formats = (3,) if all_bo3 else (1, 3)
    queries = {(a, b, fmt): Series(f"query:{i}:{fmt}", day, "", team_key(a), team_key(b), fmt, 0, ())
               for i, (a, b) in enumerate(combinations(sorted(teams), 2)) for fmt in formats}
    book = Lineups(args.lineups)
    pool = tuple(map_key(m) for m in stage.get("map_pool", CURRENT_MAPS))
    if not pool or len(set(pool)) != len(pool):
        raise ValueError("Supply a non-empty map pool with distinct names")
    data = build(read_series(args.history), queries, book,
                 read_series(args.confirmed) if args.confirmed else [], stage.get("rosters", []), pool)
    predictions, _ = train(data, day, args.train_from)
    weights = {"prior_vrs": .5, "baseline": .25, "adaptive_net": .25}
    odds = {name: dict(zip(queries, predictions[name][~data["observed"]], strict=True)) for name in weights}
    if args.window_elo:
        extra, _ = window_forecasts(data, book, odds["prior_vrs"], args.window_elo)
        odds = {"window_elo_vrs_blend": extra["window_elo_vrs_blend"]}
        weights = {"window_elo_vrs_blend": 1.0}
    models = []
    for name, values in odds.items():
        model = {"name": name, "weight": weights[name]}
        for fmt in formats:
            matrix = np.full((16, 16), .5)
            for (a, b, f), p in values.items():
                if fmt == f:
                    i, j = teams.index(a), teams.index(b)
                    matrix[i, j], matrix[j, i] = p, 1 - p
            model[f"bo{fmt}"] = matrix.tolist()
        models.append(model)
    return {"seeds": teams, "all_bo3": all_bo3, "models": models,
            "cards": stage.get("cards", {}), "completed": stage.get("completed", [])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "history", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--lineups", type=Path, help="Dated ranking and five-player snapshots")
    cli.add_argument("--confirmed", type=Path, help="Confirmed earlier-stage series, JSONL")
    cli.add_argument("--train-from", type=date.fromisoformat, default=date.min)
    cli.add_argument("--window-elo", choices=("opening", "later"), help="Use the optional windowed Elo/VRS blend")
    args = cli.parse_args()
    args.output.write_text(json.dumps(forecast(args), allow_nan=False), encoding="utf-8")
