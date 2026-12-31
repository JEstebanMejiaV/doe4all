# Everyday experiments with a few lines

`doe4all.personal` is the beginner-friendly part of the package. It answers small
questions from daily life with ordinary Python lists and dictionaries. You do not need
to learn design terminology before using it.

The full `doe4all` package is still available for larger or more technical studies. Use
`doe4all.personal` when the question sounds like one of these:

- Which of two options gives a better result?
- Which of a few two-choice settings changes the result?
- Did something change between before and after?

## Choose a function

| Your question | Use | Give it |
| --- | --- | --- |
| Which options perform better? | `compare_options` | A dictionary such as `{"coffee": [7, 8, 6], "tea": [5, 6, 5]}` |
| Did a change help the same people or things? | `compare_before_after` | Two lists in matching order |
| Which combination of two-choice settings works best? | `compare_settings` | One dictionary per trial with a `result` field |
| How many repetitions should I start with? | `how_many_trials` | A worthwhile difference and typical variation |

All comparison functions need repeated observations. One result per option cannot show
how much ordinary variation to expect.

## A short workflow

1. Choose one result to measure and keep its units consistent.
2. Decide what difference would change your decision before collecting data.
3. Repeat every option under comparable conditions.
4. Keep paired observations in the same order when using `compare_before_after`.
5. Read the confidence word together with the estimated difference and its practical size.

`goal="higher"` is the default. Use `goal="lower"` for time, error or cost, or pass a
numeric target when the best result is close to a particular value:

```python
from doe4all.personal import compare_options

print(compare_options(
    {"manual": [12, 10, 11], "automatic": [8, 9, 7]},
    goal="lower",
    noticeable_difference=2,
))
```


Open the [personal quickstart notebook](notebooks/12-personal-quickstart.ipynb) or
[launch it in Google Colab](https://colab.research.google.com/github/JEstebanMejiaV/doe4all/blob/main/docs/notebooks/12-personal-quickstart.ipynb).
Edit one data cell, run the next cell and read the answer. Colab can install the package
inside its temporary session, so nothing needs to be installed on your computer.

## Question

Suppose you want to know whether coffee or tea helps you finish more pages in an hour.
Try each option several times and keep the results in a dictionary:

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

## Why it matters

One good or bad day can make an option look better by accident. Repeating both options
makes the comparison fairer. The function looks at all the results and gives a short
answer in everyday English.

## Data

The dictionary key is the name you want to see in the answer. The list contains the
results from that option. Numbers are useful for counts, times, scores and measurements.
The functions also accept yes/no values such as `True` and `False`, or `"yes"` and
`"no"`.

Keep the result in the same units for every option. If you are comparing times, use
seconds or minutes consistently. If a smaller result is better, say so with
`goal="lower"`.

## Experiment

Before collecting data, decide what would count as a worthwhile difference. For example,
if one option must be at least two pages better before you would change your routine:

```python
answer = compare_options(
    {
        "coffee": [7, 8, 6, 7, 8, 7],
        "tea": [5, 6, 5, 6, 5, 6],
    },
    goal="higher",
    noticeable_difference=2,
)
print(answer)
```

Use `how_many_trials` when you are not sure how many repetitions to collect:

```python
from doe4all.personal import how_many_trials

trials_per_option = how_many_trials(
    noticeable_difference=2,
    typical_variation=1.5,
)
print(trials_per_option)
```

The number is a practical starting point, not a command. Use more repetitions when the
measurements vary a lot or when a small difference matters.

### Before and after

Use two lists in the same order when you measure the same people or things twice:

```python
from doe4all.personal import compare_before_after

print(
    compare_before_after(
        before=[50, 55, 60, 65],
        after=[56, 61, 66, 71],
    )
)
```

The first item in `before` belongs to the first item in `after`, the second to the second,
and so on.

### Several settings

Use a list of dictionaries when every trial changes more than one setting. Each setting
needs exactly two choices, and every complete combination needs at least two results:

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
print(compare_settings(trials))
```

## Answer

For example, this call may produce:

```text
coffee gave the highest results: 7 on average, 1.5 more than tea (5.5). This is
likely, but not certain: a gap this large would be unusual by luck alone, and a few
more trials would make it clearer.
Confidence: likely
```

Each comparison returns text containing:

- the option or setting that looks better;
- the approximate size of the difference;
- a confidence word: `clear`, `likely` or `unsure`.

`unsure` does not mean that the options are equal. It means that the collected results
are not enough to separate the difference from ordinary variation. Collect more results
before making a change.

<details>
<summary>For curious readers</summary>

The simple functions use standard checks behind the scenes, but they deliberately do not
print them in the main answer. Numeric comparisons use a difference of averages and an
uncertainty interval. Yes/no comparisons use the shares of yes answers. Before-and-after
comparisons use the change within each person or thing. The confidence word combines the
amount of data and the size of the observed variation.

An interval is a range of values that are compatible with the collected observations. A
p-value is another way to describe how surprising the observed gap would be if there were
no real difference. Neither one tells you whether a change is useful in real life, which
is why the simple answer also reports the size of the difference.

The public functions return only the plain-language answer. If you need full tables,
intervals or methods for a formal report, use the main `doe4all` modules instead.

</details>

## Common mistakes

- Do not compare results measured in different units or with different definitions.
- Do not put unrelated observations into the same option list.
- For before-and-after data, never reorder one list without applying the same reorder to
  the other list.
- If several settings change in one trial, use `compare_settings` instead of treating
  each setting as an independent option.
- A `clear` answer means the data separate the options under this simple analysis. It
  does not prove that the result will generalize to a different population or situation.

## What to do next

1. Decide what result you will measure before starting.
2. Keep the other parts of the experiment as similar as possible.
3. Try every option several times, rather than relying on one observation.
4. Read the answer together with the size of the difference, not only the confidence word.
5. If the answer is `unsure`, collect more observations and call the same function again.

These functions help organize small experiments. They are not medical, financial or
professional advice, and they cannot remove bias from an unfair experiment.
