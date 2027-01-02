# Designing experiments

All generators return a pandas `DataFrame`. Two-level designs use coded units
`-1` and `+1`.

## Factorial and screening designs

```python
import doe4all as doe

# Every combination of the levels, twice
full = doe.full_factorial({"temp": [150, 180], "time": [10, 20, 30]}, replicates=2)
print(len(full))

# A randomized 2 x 2 experiment with three independent runs per combination
runs = doe.randomized_factorial(
    {"temperature": [150, 180], "pressure": [10, 20]},
    replicates=3,
    seed=7,
)
print(runs)

# A 2^(4-1) fraction with D = ABC
frac = doe.fractional_factorial("a b c d=abc")
print(doe.resolution("a b c d=abc"))
print(doe.alias_structure("a b c d=abc"))
```

`randomized_factorial` keeps one `replicate` label for each planned run and
assigns the actual execution order in `run`. The output has 12 rows: four
temperature-pressure combinations, three runs per combination.

## Study cards and candidate comparison

A study card keeps the decisions made before data collection separate from
exploratory analyses added later. Candidate designs share the same factor
region and budget before their metrics are compared:

```python
study = doe.StudySpec(
    question="Which setting increases strength?",
    factors={
        "temperature": doe.FactorSpec("temperature", levels=(150, 180), limits=(140, 190)),
        "pressure": doe.FactorSpec("pressure", levels=(10, 20), limits=(5, 25)),
    },
    experimental_unit="one independently manufactured part",
    measurement_unit="MPa",
    response=("strength", "defect_rate"),
    direction="higher",
    effect=5,
    budget=12,
    seed=7,
    preplanned=("temperature-pressure interaction",),
    exploratory=("alternative transformations",),
)
comparison = doe.propose_designs(study, objective="interaction")
print(comparison.to_frame())
```

Use `comparison.save_csv(...)` for the report and `study.save_json(...)` for
the versioned study card. `doe.alias_extension` reports which terms separate
when a fractional design receives a single-factor fold-over.

## One-factor-at-a-time versus factorial

Changing one factor while holding the other fixed cannot reveal an interaction.
A factorial design changes both factors together and keeps the four combinations
needed to compare the two temperature effects at the two pressures.

```python
one_factor_at_a_time = doe.partially_crossed(
    {"temperature": [150, 180], "pressure": [10, 20]},
    [
        {"temperature": 150, "pressure": 10},
        {"temperature": 180, "pressure": 10},
        {"temperature": 180, "pressure": 20},
    ],
)
full_factorial = doe.full_factorial(
    {"temperature": [150, 180], "pressure": [10, 20]}
)
print(len(one_factor_at_a_time), len(full_factorial))
```

The missing fourth cell is exactly the information needed to distinguish a
pressure-dependent temperature effect from a single main effect.


```python
pb = doe.plackett_burman(7)             # 8 runs, 7 factors
l9 = doe.taguchi("L9")                  # 9 runs, four 3-level factors
dsd = doe.definitive_screening(6)       # 13 runs
print(pb.shape, l9.shape, dsd.shape)
```

## Blocking and restricted randomization

```python
rcbd = doe.randomized_block(["A", "B", "C"], n_blocks=4, seed=1)
square = doe.latin_square(list("ABCD"), seed=1)
greco = doe.graeco_latin(list("ABCD"), list("abcd"), seed=1)
incomplete = doe.bibd(list("ABCDEFG"), block_size=3, seed=1)

# Confound the three-factor interaction with two blocks
blocked = doe.confound_blocks(doe.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}), "A:B:C")

# Hard-to-change factor "oven" in whole plots, "dose" within them
split = doe.split_plot({"oven": [-1, 1]}, {"dose": [-1, 0, 1]}, replicates=3, seed=1)
print(split.head())
```

## Response surface, mixture and space-filling designs

```python
ccd = doe.central_composite(3, center=4)            # rotatable by default
bbd = doe.box_behnken(3, center=3)
lattice = doe.simplex_lattice(3, 2)                 # mixture components sum to 1
centroid = doe.simplex_centroid(3)
lhs = doe.latin_hypercube(20, 4, seed=1)
print(ccd.shape, bbd.shape, lattice.shape, centroid.shape, lhs.shape)
```

## Randomize, scale and evaluate

```python
base = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]})
runs = doe.randomize(base, seed=7, replicates=2)    # adds a "run" column
natural = doe.decode(runs, {"A": (50, 70), "B": (1, 3)})
back = doe.encode(natural, {"A": (50, 70), "B": (1, 3)})

report = doe.evaluate_design(base)
print(report.summary())
```

## Optimal designs

Pick the best `n` runs from a candidate set for a model, using the D, A, I or G
criterion.

```python
cand = doe.full_factorial({"a": [-1.0, 0.0, 1.0], "b": [-1.0, 0.0, 1.0], "c": [-1.0, 0.0, 1.0]})
formula = "a + b + c + a:b"

best = doe.optimal_design(cand, formula, n_runs=10, criterion="I", seed=1)
print(best.summary())

# Prediction variance over the region: the fraction-of-design-space curve
fds = doe.fds_curve(best.design, formula, seed=1)
print(fds["spv"].max())
print(doe.design_criteria(best.design, formula, seed=1))
```

## Augmenting a design

```python
# Resolve aliasing: add the mirror image of a resolution III fraction
fraction = doe.fractional_factorial("a b c d=ab e=ac f=bc g=abc")
folded = doe.foldover(fraction)                      # resolution IV, 16 runs, block 1 and 2

# Grow a factorial into a central composite design
factorial = doe.full_factorial({"x1": [-1, 1], "x2": [-1, 1]})
composite = doe.add_axial_points(factorial, center=3)

# Add the most informative runs to an existing design
start = doe.full_factorial({"a": [-1.0, 1.0], "b": [-1.0, 1.0]})
grid = doe.full_factorial({"a": [-1.0, 0.0, 1.0], "b": [-1.0, 0.0, 1.0]})
bigger = doe.augment_d_optimal(start, grid, "a + b + a:b + I(a**2) + I(b**2)", n_add=4)
print(len(folded), len(composite), len(bigger))
```

## Planning reports and decisions

The decision reviews the cheapest analytically adequate plan or the most powerful affordable one. It withholds confirmation when simulation is absent, any lower power bound misses the target, a fit fails, the null rate is convincingly excessive or a scenario has negative expected net benefit. The Spanish narrative gives the missed-detection risk and additional budget. Markdown and Excel carry the underlying tables. PDF and HTML include a graphical comparison when plotting is available.

```python
import doe4all as doe
comparison = doe.compare_plans([8,12,16], budget=400, costs=doe.PlanCosts(100,25),
    minimum_effect=1, sigma=1, assignment_unit="part", seed=7)
report = doe.create_planning_report(comparison)
print(report.interpretation.summary())
report.to_markdown("planning.md")
report.to_html("planning.html")
```

::: doe4all.planning_report

## Planning validation and benchmarks

Choose checks before inspecting the validation seed. The first case tests whether nominal power survives losses and noise. The benchmark compares independent parts, paired blocks and three runs per tray. Timings are local medians including sizing and five scenarios. Compare machines or releases under identical settings. A failed target under stress is a design limitation. Check analytical agreement and null calibration separately.

```python
import doe4all as doe
plans = doe.compare_plans([12,34], minimum_effect=1, sigma=1, assignment_unit="part",
    costs=doe.PlanCosts(100,25), budget=950, n_sim=0, seed=42)
validation = doe.validate_plans(plans, seed=123)
print(validation[["runs","scenario","rejection_rate","coverage","passed","issues"]])
print(doe.benchmark_planning(n_sim=500, repeats=2))
```

::: doe4all.validation
