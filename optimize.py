"""Find pre-stage tickets with high probability of five hits on independent draws."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from exact_swiss import sample_outcomes
from local_search import suggest_card


def bitplanes(draws):
    return [[int.from_bytes(np.packbits(draws[:, i] == role, bitorder="little").tobytes(), "little")
             for i in range(16)] for role in (1, 2, 3)]


def pass_count(ticket, planes):
    # levels[k] marks draws with at least k+1 correct picks so far.
    levels = [0] * 5
    for mask, plane in zip(ticket, planes):
        for i, hits in enumerate(plane):
            if mask & (1 << i):
                for k in range(4, 0, -1):
                    levels[k] |= levels[k - 1] & hits
                levels[0] |= hits
    return levels[4].bit_count()


def search(data, executable, count, seed, top):
    if data.get("completed"):
        raise ValueError("Ticket selection is for pre-stage use")
    if count < 100 or not 1 <= top <= 2048:
        raise ValueError("Use at least 100 draws per evaluation split and 1 to 2048 finalists")
    streams = np.random.SeedSequence(seed).spawn(3)
    draws = sample_outcomes(data, 16384 if executable else count, streams[0])
    if executable:
        executable = executable.absolute()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            draws.tofile(directory / "search.bin")
            subprocess.run([str(executable)], cwd=directory, check=True, stdout=subprocess.DEVNULL)
            rows = np.loadtxt(directory / "shortlist.txt", dtype=int, ndmin=2)
        candidates = [tuple(map(int, row[1:])) for row in rows]
        method = "exhaustive_sample_search"
    else:
        rng = np.random.default_rng(streams[0].spawn(1)[0])
        initial = suggest_card(draws)
        candidates = set()
        for start in [initial] + [rng.permutation(initial) for _ in range(16)]:
            roles = suggest_card(draws, start)
            candidates.add(tuple(sum(1 << i for i in range(16) if roles[i] == role) for role in (1, 2, 3)))
        method = "multi_start_local_search"
    selection = bitplanes(sample_outcomes(data, count, streams[1]))
    ranked = sorted(candidates, key=lambda t: (-pass_count(t, selection), t))
    test = bitplanes(sample_outcomes(data, count, streams[2]))
    finalists = []
    for ticket in ranked[:top]:
        card = {slot: [name for i, name in enumerate(data["seeds"]) if mask & (1 << i)]
                for slot, mask in zip(("3-0", "advances", "0-3"), ticket)}
        finalists.append({"card": card, "selection_rate": pass_count(ticket, selection) / count,
                          "held_out_pass_rate": pass_count(ticket, test) / count})
    return {"method": method, "search_draws": len(draws), "selection_draws": count,
            "test_draws": count, "shortlisted": len(candidates), "finalists": finalists}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--search-exe", type=Path, help="Compiled shortlist.cpp for all 10,090,080 legal cards")
    cli.add_argument("--draws", type=int, default=20000, help="Size of each selection and test split")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--top", type=int, default=5)
    args = cli.parse_args()
    result = search(json.loads(args.input.read_text(encoding="utf-8-sig")), args.search_exe,
                    args.draws, args.seed, args.top)
    print(json.dumps(result, ensure_ascii=False, indent=2))
