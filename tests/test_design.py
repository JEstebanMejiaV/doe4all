import itertools
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import doe4all as doe
from doe4all import _tables
from doe4all._formula import build_model_matrix

levels_st = st.dictionaries(
    st.sampled_from(list("ABCD")),
    st.lists(st.integers(0, 9), min_size=1, max_size=4, unique=True),
    min_size=1,
    max_size=4,
)


# Feature: doe-library, Property 1: Full factorial completeness
@given(levels_st, st.integers(1, 3))
def test_full_factorial_completeness(levels, reps):
    df = doe.full_factorial(levels, replicates=reps)
    assert len(df) == reps * math.prod(len(v) for v in levels.values())
    counts = df.value_counts()
    assert (counts == reps).all()
    assert len(counts) == math.prod(len(v) for v in levels.values())
    for name, lv in levels.items():
        assert set(df[name]) == set(lv)


@st.composite
def generators_st(draw):
    nb = draw(st.integers(3, 4))
    base = list("abcd"[:nb])
    r = draw(st.integers(1, 2))
    toks = list(base)
    for g in "ef"[:r]:
        word = draw(
            st.lists(st.sampled_from(base), min_size=1, max_size=nb, unique=True)
        )
        toks.append(f"{g}={''.join(sorted(word))}")
    return " ".join(toks)


# Feature: doe-library, Property 2: Fractional factorial generator relation
@given(generators_st())
def test_fractional_generator_relation(gen):
    df = doe.fractional_factorial(gen)
    assert np.isin(df.to_numpy(), [-1, 1]).all()
    for tok in gen.split():
        if "=" in tok:
            g, w = tok.split("=")
            assert (df[g] == np.prod([df[c] for c in w], axis=0)).all()


def _col(df, word):
    if word == "I":
        return np.ones(len(df))
    return np.prod([df[c].to_numpy() for c in word], axis=0)


# Feature: doe-library, Property 3: Resolution and aliasing consistency
@given(generators_st())
def test_resolution_and_aliasing(gen):
    df = doe.fractional_factorial(gen)
    letters = list(df.columns)
    shortest = min(
        r
        for r in range(1, len(letters) + 1)
        for combo in itertools.combinations(letters, r)
        if (_col(df, combo) == 1).all()
    )
    assert doe.resolution(gen) == shortest
    for eff, aliases in doe.alias_structure(gen, max_order=2).items():
        for a in aliases:
            assert np.array_equal(_col(df, eff), _col(df, a))


# Feature: doe-library, Property 4: Orthogonal screening designs
@given(st.integers(1, 31))
def test_plackett_burman_orthogonal(k):
    df = doe.plackett_burman(k)
    n = len(df)
    assert n % 4 == 0 and n > k
    X = df.to_numpy()
    assert np.array_equal(X.T @ X, n * np.eye(k, dtype=int))


@given(st.sampled_from(_tables.CONFERENCE_ORDERS))
def test_definitive_screening_structure(k):
    df = doe.definitive_screening(k)
    assert len(df) == 2 * k + 1
    X = df.to_numpy()
    assert (X[-1] == 0).all()
    assert np.array_equal(X[:k], -X[k : 2 * k])


@pytest.mark.parametrize(
    "name,shape",
    [
        ("L4", (4, 3)),
        ("L8", (8, 7)),
        ("L9", (9, 4)),
        ("L12", (12, 11)),
        ("L16", (16, 15)),
    ],
)
def test_taguchi_arrays(name, shape):
    df = doe.taguchi(name)
    assert df.shape == shape
    for a, b in itertools.combinations(df.columns, 2):
        # every level pair appears equally often
        assert df.groupby([a, b]).size().nunique() == 1


# Feature: doe-library, Property 5: Blocked and square structure
@given(st.integers(2, 6), st.integers(1, 6), st.integers(0, 100))
def test_block_and_latin_structure(t, nb, seed):
    tr = [f"T{i}" for i in range(t)]
    rb = doe.randomized_block(tr, nb, seed=seed)
    assert (
        rb.groupby("block")["treatment"].apply(lambda s: sorted(s) == sorted(tr))
    ).all()
    ls = doe.latin_square(tr, seed=seed)
    for key in ("row", "col"):
        assert (ls.groupby(key)["treatment"].nunique() == t).all()


@given(st.sampled_from([3, 4, 5, 7]), st.integers(0, 100))
def test_graeco_latin(n, seed):
    a, b = list("ABCDEFG")[:n], list("abcdefg")[:n]
    g = doe.graeco_latin(a, b, seed=seed)
    for col in ("treatment_a", "treatment_b"):
        for key in ("row", "col"):
            assert (g.groupby(key)[col].nunique() == n).all()
    assert len(set(zip(g["treatment_a"], g["treatment_b"]))) == n * n


# Feature: doe-library, Property 6: Confounding and split-plot structure
@given(st.integers(3, 4), st.data())
def test_confounding(k, data):
    names = list("ABCD"[:k])
    design = doe.full_factorial({n: [-1, 1] for n in names})
    eff = data.draw(
        st.lists(st.sampled_from(names), min_size=2, max_size=k, unique=True)
    )
    out = doe.confound_blocks(design, ":".join(eff))
    contrast = np.prod([out[n] for n in eff], axis=0)
    for b, grp in out.groupby("block"):
        assert len(set(contrast[grp.index])) == 1
    assert out["block"].nunique() == 2
    assert len(set(contrast[out["block"] == 1])) == 1
    assert set(contrast[out["block"] == 1]).isdisjoint(set(contrast[out["block"] == 2]))


@given(st.integers(1, 3), st.integers(1, 3), st.integers(1, 2), st.integers(0, 50))
def test_split_plot(nw, ns, reps, seed):
    whole = {f"W{i}": [-1, 1] for i in range(nw)}
    sub = {f"S{i}": [-1, 1] for i in range(ns)}
    df = doe.split_plot(whole, sub, replicates=reps, seed=seed)
    assert len(df) == reps * 2**nw * 2**ns
    for w in whole:
        assert (df.groupby("whole_plot")[w].nunique() == 1).all()
    assert df["whole_plot"].nunique() == reps * 2**nw


# Feature: doe-library, Property 7: Response surface geometry
@given(st.integers(2, 5), st.integers(0, 6))
def test_ccd_geometry(k, c):
    rot = doe.central_composite(k, center=c)
    assert len(rot) == 2**k + 2 * k + c
    assert rot.abs().max().max() == pytest.approx((2**k) ** 0.25)
    face = doe.central_composite(k, center=c, face=True)
    assert face.abs().max().max() == 1.0


@given(st.integers(3, 6), st.integers(0, 6))
def test_box_behnken_geometry(k, c):
    bb = doe.box_behnken(k, center=c)
    assert len(bb) == 2 * k * (k - 1) + c
    assert np.isin(bb.to_numpy(), [-1, 0, 1]).all()


# Feature: doe-library, Property 8: Mixture designs sum to one
@given(st.integers(2, 5), st.integers(1, 4))
def test_simplex_lattice(q, m):
    df = doe.simplex_lattice(q, m)
    assert len(df) == math.comb(q + m - 1, m)
    assert np.allclose(df.sum(axis=1), 1.0)
    assert (df >= 0).all().all()


@given(st.integers(2, 7))
def test_simplex_centroid(q):
    df = doe.simplex_centroid(q)
    assert len(df) == 2**q - 1
    assert np.allclose(df.sum(axis=1), 1.0)


# Feature: doe-library, Property 9: Latin hypercube stratification
@given(st.integers(1, 40), st.integers(1, 5), st.integers(0, 1000))
def test_latin_hypercube(n, k, seed):
    df = doe.latin_hypercube(n, k, seed=seed)
    assert ((df >= 0) & (df < 1)).all().all()
    for c in df:
        assert sorted(np.floor(df[c] * n).astype(int)) == list(range(n))


# Feature: doe-library, Property 10: D-optimal selection
@given(st.integers(4, 9), st.integers(0, 50))
def test_d_optimal(n_runs, seed):
    cand = doe.full_factorial({"a": [-1, 0, 1], "b": [-1, 0, 1]})
    formula = "a + b + a:b"
    res = doe.d_optimal(cand, formula, n_runs, seed=seed, n_starts=15)
    assert len(res.design) == n_runs
    keys = set(map(tuple, cand.to_numpy()))
    assert all(tuple(r) in keys for r in res.design.to_numpy())
    X = build_model_matrix(res.design, formula)[0].to_numpy(float)
    assert res.d_efficiency == pytest.approx(doe.design._d_efficiency(X))
    assert 0 < res.d_efficiency <= 1.0 + 1e-9
    rng = np.random.default_rng(seed)
    for _ in range(5):
        idx = rng.choice(len(cand), n_runs, replace=False)
        sub = build_model_matrix(cand.iloc[idx], formula)[0].to_numpy(float)
        s, ld = np.linalg.slogdet(sub.T @ sub)
        if s > 0:
            assert res.log_det >= ld - 1e-8


# Feature: doe-library, Property 12: Randomization is a permutation
@given(levels_st, st.integers(1, 3), st.integers(0, 100))
def test_randomize_permutation(levels, reps, seed):
    base = doe.full_factorial(levels)
    out = doe.randomize(base, seed=seed, replicates=reps)
    assert list(out["run"]) == list(range(1, len(out) + 1))
    got = out.drop(columns="run").value_counts()
    want = pd.concat([base] * reps).value_counts()
    assert got.sort_index().equals(want.sort_index())


def test_randomized_factorial_temperature_pressure_design():
    design = doe.randomized_factorial(
        {"temperature": [150, 180], "pressure": [10, 20]},
        replicates=3,
        seed=7,
    )

    assert list(design.columns) == ["run", "temperature", "pressure", "replicate"]
    assert list(design["run"]) == list(range(1, 13))
    assert set(design["replicate"]) == {1, 2, 3}
    assert (
        design.groupby(["temperature", "pressure"], sort=True)["replicate"]
        .value_counts()
        .eq(1)
        .all()
    )
    assert len(design.groupby(["temperature", "pressure"])) == 4
    assert design.groupby(["temperature", "pressure"]).size().eq(3).all()
    canonical = pd.concat(
        [
            doe.full_factorial(
                {"temperature": [150, 180], "pressure": [10, 20]}
            ).assign(replicate=i)
            for i in range(1, 4)
        ],
        ignore_index=True,
    )
    assert not design[["temperature", "pressure", "replicate"]].equals(canonical)

    expected = doe.randomized_factorial(
        {"temperature": [150, 180], "pressure": [10, 20]},
        replicates=3,
        seed=7,
    )
    pd.testing.assert_frame_equal(design, expected)


def test_randomized_factorial_requires_positive_replicates():
    with pytest.raises(ValueError):
        doe.randomized_factorial({"temperature": [150, 180], "pressure": [10, 20]}, 0)
    with pytest.raises(TypeError):
        doe.randomized_factorial({"temperature": [150, 180], "pressure": [10, 20]}, 1.5)


# Feature: doe-library, Property 13: Design evaluation metrics
@given(st.integers(2, 5))
def test_evaluate_design(k):
    df = doe.full_factorial({f"x{i}": [-1, 1] for i in range(k)})
    rep = doe.evaluate_design(df)
    assert rep.n_runs == 2**k
    assert rep.max_abs_correlation == pytest.approx(0.0, abs=1e-12)
    assert rep.d_efficiency == pytest.approx(1.0)
    ccd = doe.central_composite(k)
    expected = np.abs(np.corrcoef(ccd.to_numpy(), rowvar=False) - np.eye(k)).max()
    assert doe.evaluate_design(ccd).max_abs_correlation == pytest.approx(expected)


# Feature: doe-library, Property 14: Coding round trip
@given(
    st.integers(2, 3),
    st.lists(
        st.tuples(st.floats(-100, 100), st.floats(0.1, 100)), min_size=3, max_size=3
    ),
)
def test_coding_round_trip(k, bounds):
    design = doe.central_composite(k, center=2)
    ranges = {
        f"x{i + 1}": (bounds[i][0], bounds[i][0] + bounds[i][1]) for i in range(k)
    }
    nat = doe.decode(design, ranges)
    back = doe.encode(nat, ranges)
    pd.testing.assert_frame_equal(back, design, atol=1e-8, rtol=0)


def test_decode_values():
    df = pd.DataFrame({"t": [-1.0, 0.0, 1.0]})
    assert list(doe.decode(df, {"t": (10, 20)})["t"]) == [10.0, 15.0, 20.0]


# ---- example and edge-case tests ---------------------------------------


def test_legacy_fractional_generators_still_work():
    df = doe.fractional_factorial("a b c abc")
    assert (df["a"] * df["b"] * df["c"] * df["abc"] == 1).all()


@pytest.mark.parametrize("gens", ["a b abz", "a b d=abz", "d=ab", "a b a=ab", "A b"])
def test_invalid_generators(gens):
    with pytest.raises(ValueError):
        doe.fractional_factorial(gens)


def test_invalid_generator_names_word():
    with pytest.raises(ValueError, match="abz"):
        doe.fractional_factorial("a b abz")


def test_empty_factor_named():
    with pytest.raises(ValueError, match="'B'"):
        doe.full_factorial({"A": [1, 2], "B": []})


def test_known_resolutions():
    assert doe.resolution("a b c d=abc") == 4
    assert doe.resolution("a b c d=ab") == 3
    with pytest.raises(ValueError):
        doe.resolution("a b c")


def test_screening_limits():
    with pytest.raises(ValueError, match="31"):
        doe.plackett_burman(32)
    with pytest.raises(ValueError, match="supported"):
        doe.definitive_screening(5)
    with pytest.raises(ValueError):
        doe.taguchi("L99")


def test_bibd_parameters():
    df = doe.bibd(list("ABCDEFG"), 3, seed=0)
    assert df["block"].nunique() == 7
    pairs = {}
    for _, g in df.groupby("block"):
        for p in itertools.combinations(sorted(g["treatment"]), 2):
            pairs[p] = pairs.get(p, 0) + 1
    assert set(pairs.values()) == {1}
    with pytest.raises(ValueError):
        doe.bibd(list(range(20)), 7)
    with pytest.raises(ValueError):
        doe.bibd(list("ABC"), 3)


@pytest.mark.parametrize("n", [2, 6])
def test_graeco_latin_nonexistent(n):
    with pytest.raises(ValueError):
        doe.graeco_latin(list(range(n)), list(range(n)))


def test_minimum_k_errors():
    with pytest.raises(ValueError):
        doe.central_composite(1)
    with pytest.raises(TypeError):
        doe.central_composite(2.5)
    with pytest.raises(ValueError):
        doe.central_composite(2, alpha=np.inf)
    with pytest.raises(ValueError):
        doe.box_behnken(2)
    with pytest.raises(TypeError):
        doe.box_behnken(3.5)


def test_d_optimal_too_few_runs():
    cand = doe.full_factorial({"a": [-1, 1], "b": [-1, 1]})
    with pytest.raises(ValueError):
        doe.d_optimal(cand, "a + b + a:b", 3)


def test_d_optimal_seed_determinism():
    cand = doe.full_factorial({"a": [-1, 0, 1], "b": [-1, 0, 1]})
    r1 = doe.d_optimal(cand, "a + b", 5, seed=3)
    r2 = doe.d_optimal(cand, "a + b", 5, seed=3)
    pd.testing.assert_frame_equal(r1.design, r2.design)


def test_randomize_invalid_replicates():
    base = doe.full_factorial({"a": [-1, 1]})
    with pytest.raises(ValueError):
        doe.randomize(base, replicates=0)
    with pytest.raises(TypeError):
        doe.randomize(base, replicates=1.5)
