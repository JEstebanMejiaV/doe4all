"""Constant tables and small combinatorial constructions."""

from __future__ import annotations

import numpy as np

# Cyclic generator rows for Plackett-Burman designs (N = 12, 20, 24).
PB_GENERATORS = {
    12: "++-+++---+-",
    20: "++--++++-+-+----++-",
    24: "+++++-+-++--++--+-+----",
}

# Balanced incomplete block designs as lists of blocks of treatment indices.
# Keys are (v, k).
BIBD_CATALOG: dict[tuple[int, int], list[tuple[int, ...]]] = {
    (4, 3): [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
    (7, 3): [tuple(sorted(((x + s) % 7) for x in (0, 1, 3))) for s in range(7)],
    (7, 4): [tuple(sorted(((x + s) % 7) for x in (0, 1, 2, 4))) for s in range(7)],
    (13, 4): [tuple(sorted(((x + s) % 13) for x in (0, 1, 3, 9))) for s in range(13)],
    (6, 3): [
        (0, 1, 2), (0, 1, 3), (0, 2, 4), (0, 3, 5), (0, 4, 5),
        (1, 2, 5), (1, 3, 4), (1, 4, 5), (2, 3, 4), (2, 3, 5),
    ],  # fmt: skip
}


def _affine_plane_3():
    pts = lambda x, y: 3 * (x % 3) + (y % 3)  # noqa: E731
    blocks = []
    for c in range(3):
        blocks.append(tuple(sorted(pts(x, c) for x in range(3))))
        blocks.append(tuple(sorted(pts(c, y) for y in range(3))))
        blocks.append(tuple(sorted(pts(x, x + c) for x in range(3))))
        blocks.append(tuple(sorted(pts(x, 2 * x + c) for x in range(3))))
    return blocks


BIBD_CATALOG[(9, 3)] = _affine_plane_3()


def hadamard(n: int) -> np.ndarray:
    """Sylvester Hadamard matrix of order n (a power of 2)."""
    if n < 1 or n & (n - 1):
        raise ValueError("n must be a power of 2")
    h = np.array([[1]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def plackett_burman_matrix(n_runs: int) -> np.ndarray:
    """Plackett-Burman matrix with ``n_runs - 1`` columns of +/-1."""
    if n_runs in PB_GENERATORS:
        gen = np.array([1 if c == "+" else -1 for c in PB_GENERATORS[n_runs]])
        rows = [np.roll(gen, i) for i in range(n_runs - 1)]
        rows.append(-np.ones(n_runs - 1, dtype=int))
        return np.array(rows)
    if n_runs >= 4 and not n_runs & (n_runs - 1):
        return hadamard(n_runs)[:, 1:]
    raise ValueError(f"no Plackett-Burman design for {n_runs} runs")


PB_RUN_SIZES = [4, 8, 12, 16, 20, 24, 32]


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % d for d in range(2, int(n**0.5) + 1))


def conference_matrix(order: int) -> np.ndarray:
    """Paley conference matrix of order q+1 for prime q (C C^T = q I)."""
    q = order - 1
    if not is_prime(q) or q < 3:
        raise ValueError(f"no conference matrix available for order {order}")
    squares = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in squares else -1)  # noqa: E731
    c = np.zeros((order, order), dtype=int)
    c[0, 1:] = 1
    c[1:, 0] = 1 if q % 4 == 1 else -1
    for i in range(q):
        for j in range(q):
            c[i + 1, j + 1] = chi(i - j)
    return c


CONFERENCE_ORDERS = [k for k in range(4, 40, 2) if is_prime(k - 1)]

# GF(4) multiplication table, elements 0, 1, x=2, x+1=3 (addition is XOR).
GF4_MUL = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
