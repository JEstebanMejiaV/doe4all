# Everyday experiments with four simple functions

`doe4all.personal` is the beginner route for a small, low-stakes comparison. It is
for people who have a few repeated observations and want a short answer in plain
English. It does not replace a study plan, a formal analysis, or professional advice.

The facade intentionally contains only these four functions:

- `compare_options` compares two or more options from separate trial lists.
- `compare_before_after` compares measurements from the same subjects before and after a
  change.
- `compare_settings` compares two-choice settings using a complete, repeated grid of
  combinations.
- `how_many_trials` gives a starting number of trials per option for a simple numeric
  two-option comparison.

The functions accept observations that have already been collected. They do not create
an assignment order, randomize rows, identify the experimental unit, check whether an
assignment was fair, or prove that one choice caused a change. Row order is meaningful
only for the paired `before` and `after` inputs.

## Choose a function

| Question | Function | Required input | Returned result |
| --- | --- | --- | --- |
| Which options give better results? | `compare_options` | A mapping from at least two non-empty option names to at least two results per option. | A plain-text answer naming the leading option, its approximate difference from the runner-up, and a confidence label. |
| Did a change alter the same subjects? | `compare_before_after` | Two sequences of at least three measurements, with matching positions for the same subjects or things. | A plain-text answer describing the average within-subject change and a confidence label. |
| Which combination of two-choice settings looks best? | `compare_settings` | A sequence of records with two to four setting names and a `result`; every setting must have two choices and every combination at least two results. | A plain-text summary of setting effects, supported two-setting interactions, the best combination tried, and a confidence label. |
| How many repetitions should I start with? | `how_many_trials` | A positive noticeable difference and positive typical variation in the same units. | A plain integer: the suggested number of trials **per option**. |

The three comparison functions accept numeric results, numeric text, or consistent yes/no
results (`True`/`False`, or `yes`/`no`, `y`/`n`, `true`/`false`). Do not mix numeric and
yes/no results, leave missing values, or use non-finite values. Keep the result definition
and units the same across all rows. `how_many_trials` accepts positive finite numbers only.

## Shared options and output

The comparison functions use the same optional arguments:

- `goal="higher"` is the default. Use `goal="lower"` when smaller values are better.
- Pass a numeric `goal` when results closest to a target are best. The comparison then
  uses distance from that target rather than simply choosing the largest or smallest
  value.
- `noticeable_difference` is an optional positive value in the result's units. It says
  what change would matter to your decision. For yes/no results, give a share such as
  `0.10` for ten percentage points.

Each comparison returns one `str`, not a table or a structured estimate. It contains a
short interpretation and `Confidence: clear`, `Confidence: likely`, or
`Confidence: unsure`. The label describes how clearly the supplied observations separate
the comparison under this small calculation. It is not the probability that the choice
is correct, and it does not measure practical importance by itself.

## `compare_options`: separate trial lists

### Input

Pass a mapping whose keys are non-empty option names and whose values are sequences of
at least two results. For example, each list can contain the result of trying one route,
recipe, study method, or product several times:

```python
from doe4all.personal import compare_options

answer = compare_options(
    {
        "coffee": [7, 8, 6, 7],
        "tea": [5, 6, 5, 6],
    }
)
print(answer)
```

With more than two options, the short answer compares the best-looking option with the
runner-up and says when the remaining options are further behind. It does not provide a
separate adjusted conclusion for every pair.

### Interpretation

For numeric results, the answer compares average results, or average distance to a
numeric target. For yes/no results, it compares the shares of `yes` answers. The function
uses the observed spread to label the result `clear`, `likely`, or `unsure`. If you pass
`noticeable_difference` and the data are compatible with a gap smaller than that value,
it may say that the options are practically the same.

For example, a lower-is-better comparison can be written as:

```python
answer = compare_options(
    {"manual": [12, 10, 11], "automatic": [8, 9, 7]},
    goal="lower",
    noticeable_difference=2,
)
print(answer)
```

### Assumptions and limitations

This function treats separate option lists as independent and does not randomize the
trials. See [personal comparisons](limitations.md#personal-comparisons) for the full
statement.

## `compare_before_after`: paired measurements

### Input

Pass `before` and `after` sequences with the same length and at least three positions.
Position `i` in `before` must belong to the same person or thing as position `i` in
`after`:

```python
from doe4all.personal import compare_before_after

answer = compare_before_after(
    before=[50, 55, 60, 65],
    after=[56, 61, 66, 71],
    noticeable_difference=3,
)
print(answer)
```

### Interpretation

The function first forms one change for each position, `after - before`, then summarizes
the average change. With `goal="higher"` or `goal="lower"`, the wording says whether the
change moved in the requested direction. With a numeric goal, it instead asks whether the
measurements moved closer to that target. A yes/no input compares the share of `yes`
answers before and after.

### Assumptions and limitations

The two sequences are paired by position, so apply any sort or drop to both. The result
is not automatically a causal effect. See
[personal comparisons](limitations.md#personal-comparisons) for the full statement.

## `compare_settings`: a complete two-choice grid

### Input

Pass one mapping per trial. Each mapping must contain a `result` and the same two to four
setting names. Every setting must have exactly two non-empty text choices, every complete
combination must appear, and every combination must have at least two results:

```python
from doe4all.personal import compare_settings

trials = [
    {"rest": "60 s", "music": "no music", "result": 39},
    {"rest": "60 s", "music": "no music", "result": 40},
    {"rest": "60 s", "music": "music", "result": 40},
    {"rest": "60 s", "music": "music", "result": 41},
    {"rest": "120 s", "music": "no music", "result": 44},
    {"rest": "120 s", "music": "no music", "result": 45},
    {"rest": "120 s", "music": "music", "result": 45},
    {"rest": "120 s", "music": "music", "result": 46},
]
print(compare_settings(trials, noticeable_difference=2))
```

A missing combination or a combination with only one result is rejected. The function
also rejects rows with different keys, more or fewer than four settings, or a setting
with anything other than two choices.

### Interpretation

The answer describes how each choice changes the result when averaged across the other
settings, then names the best combination that was actually tried. With numeric results,
it may also report a clear two-setting interaction when the supplied grid supports that
calculation. Yes/no results are summarized by shares and setting comparisons; the short
answer does not promise interaction analysis for yes/no data.

### Assumptions and limitations

The function does not infer missing combinations and treats rows as independent. Its
effects are screening summaries. See
[personal comparisons](limitations.md#personal-comparisons) for the full statement.

## `how_many_trials`: a starting number per option

### Input and output

Pass two positive finite numbers in the same units:

- `noticeable_difference`: the smallest difference worth acting on;
- `typical_variation`: the usual one-trial spread you expect.

The function returns an `int`, not a total sample size and not a guarantee:

```python
from doe4all.personal import how_many_trials

trials_per_option = how_many_trials(
    noticeable_difference=2,
    typical_variation=1.5,
)
print(trials_per_option)
```

### Interpretation and limitations

The current calculation is a simple two-option, equal-allocation, two-sided planning
calculation targeting about 80% power at a 5% threshold. It uses the ratio of the
noticeable difference to the typical variation and returns the suggested count for each
option, with a minimum of two. The ratio must be large enough to produce a finite,
reasonable suggestion.

Treat the integer as a planning starting point. For the cases it does not cover, see
[personal comparisons](limitations.md#personal-comparisons) and use a professional design
and sample-size workflow.

## How to read the answer

`clear`, `likely`, and `unsure` are labels from simple calculations, not probabilities
(see [personal comparisons](limitations.md#personal-comparisons)). A `clear` or `likely`
answer still needs a practical check: is the difference large enough, measured reliably
enough, and relevant to the people or process affected?

The four functions intentionally return no model table, interval, assignment record,
estimand, or audit trail. If those are required, move to the [professional design
route](design.md), the [analysis guide](analysis.md), or the [advanced observational
guide](observational.md).

## Supported symbols

`doe4all.personal` has exactly four supported functions. Import them from
`doe4all.personal`; they are intentionally not copied into the top-level `doe4all`
namespace.

The public contract is the accepted input shape, validation behavior, returned type, and
plain-language interpretation described on this page. The internal statistical
calculation is a small screening shortcut, not an extension point.

```python
from doe4all.personal import compare_options

answer = compare_options(
    {"manual": [12, 10, 11], "automatic": [8, 9, 7]},
    goal="lower",
    noticeable_difference=2,
)
print(answer)
```

::: doe4all.personal

## Next step

1. Decide the result, units, and worthwhile difference before collecting observations.
2. Keep the conditions comparable and record every trial, including unsuccessful ones.
3. Use the function that matches the data structure, then read the difference together
   with its confidence label.
4. Repeat the comparison on new observations before making an important change.
5. If the question affects a medical, financial, safety-critical, or professional
   decision, stop at this shortcut and use an appropriate qualified design and review.

These functions help organize small experiments. They do not remove bias, establish
randomization, or provide medical, financial, or professional advice.
