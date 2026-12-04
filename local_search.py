from itertools import combinations

import numpy as np


def suggest_card(outcomes, initial_roles=None):
    # Repeatedly swap roles, including the unselected role, using the five-hit objective.
    hits = np.stack([np.zeros_like(outcomes), *(outcomes == role for role in (1, 2, 3))])
    hits = hits.transpose(0, 2, 1).astype(np.int8)
    rates = hits.mean(axis=2)
    if initial_roles is None:
        roles = np.zeros(outcomes.shape[1], dtype=np.int8)
        for role, count in ((1, 2), (3, 2), (2, 6)):
            available = np.flatnonzero(roles == 0)
            selected = available[np.argsort(-rates[role, available], kind="stable")[:count]]
            roles[selected] = role
    else:
        roles = initial_roles.copy()
    score = hits[roles, np.arange(len(roles))].sum(axis=0)
    for _ in range(8):
        best, choice = np.count_nonzero(score >= 5), None
        for a, b in combinations(range(len(roles)), 2):
            x, y = roles[a], roles[b]
            if x == y:
                continue
            swapped = score - hits[x, a] - hits[y, b] + hits[x, b] + hits[y, a]
            count = np.count_nonzero(swapped >= 5)
            if count > best:
                best, choice = count, (a, b, swapped)
        if choice is None:
            break
        a, b, score = choice
        roles[a], roles[b] = roles[b], roles[a]
    return roles
