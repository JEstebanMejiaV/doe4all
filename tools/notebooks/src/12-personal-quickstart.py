# %% [markdown]
# # Case 12: Try an everyday experiment in a few minutes
#
# | | |
# | --- | --- |
# | **Field** | Everyday decisions, home, work and exercise |
# | **Question** | Can a few repeated observations help me choose between two everyday options? |
# | **Methods** | Direct comparisons with `doe4all.personal`, plain-language answers and simple charts |
# | **What you need to do** | Edit the small data cells, run them, and replace the examples with your own measurements |
#
# This is the shortest route from a question to an answer with `doe4all.personal`. You can
# run it in Jupyter or open the notebook in Google Colab. In Colab, install the package in
# the first setup cell if the environment does not already have it. You do not need to
# install the full scientific stack on your computer just to try the examples online.
#
# > **The data below are examples.** They are made up so that the notebook has a stable
# > answer. Replace them with your own measurements before making a decision. This is not
# > medical, financial or professional advice.

# %% [markdown]
# ## Question
#
# The example question is: **does coffee or tea help me finish more pages in an hour?**
# Instead of remembering one especially good morning, we write down several mornings for
# each option. The same small workflow works for cooking, commuting, studying, sleep,
# gardening or training.

# %% [markdown]
# ## Why it matters
#
# A single observation contains two things mixed together: the option you tried and the
# ordinary ups and downs of the day. Repeating each option gives those ups and downs a
# chance to appear on both sides of the comparison. It still does not make an unfair
# experiment fair, so keep the important conditions similar and write down every result.
#
# The functions in this notebook do not ask you to build a model or read a table. They
# return a short answer with the difference and one of three confidence words: **clear**,
# **likely** or **unsure**. Read the size of the difference as well as the confidence word.

# %% [markdown]
# ## Data
#
# The first input is a dictionary. Each key names an option and each list contains the
# results from that option. This is the cell you would edit after collecting your own
# data. Keep all results in the same units, and use `goal="lower"` when a smaller result
# is better, such as minutes spent on a journey.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import matplotlib.pyplot as plt
import numpy as np

from doe4all.personal import (
    compare_before_after,
    compare_options,
    compare_settings,
)

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)

# Edit this dictionary with your own repeated measurements.
page_results = {
    "coffee": [7, 8, 6, 7, 8, 7],
    "tea": [5, 6, 5, 6, 5, 6],
}
page_results

# %% [markdown]
# ## Experiment
#
# Start by comparing the two options. The function accepts the dictionary directly. In a
# real experiment, decide what one result means before you start: pages completed in one
# hour, minutes to work, number of successful tasks, or another measurement you can
# repeat in the same way.

# %%
answer = compare_options(page_results, goal="higher", noticeable_difference=2)
print(answer)

# %%
fig, ax = plt.subplots()
for position, (name, values) in enumerate(page_results.items()):
    ax.scatter(np.full(len(values), position), values, label=name)
    ax.plot(position, np.mean(values), "_", color="black", markersize=35, linewidth=3)
ax.set_xticks(range(len(page_results)), list(page_results))
ax.set_ylabel("pages completed")
ax.set_title("Each dot is one observation")
plt.show()

# %% [markdown]
# A combination question uses one dictionary per trial. Here the result is the number of
# tasks completed in an hour, with two choices for rest and two choices for music. Every
# complete combination appears twice. In your own data, keep the setting names short and
# use the result key for the one measurement you want to compare.

# %%
setting_results = [
    {"rest": "short", "music": "no music", "result": 8},
    {"rest": "short", "music": "no music", "result": 9},
    {"rest": "short", "music": "music", "result": 9},
    {"rest": "short", "music": "music", "result": 8},
    {"rest": "long", "music": "no music", "result": 11},
    {"rest": "long", "music": "no music", "result": 10},
    {"rest": "long", "music": "music", "result": 10},
    {"rest": "long", "music": "music", "result": 11},
]
print(compare_settings(setting_results, goal="higher"))

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, setting in zip(axes, ("rest", "music")):
    choices = list(dict.fromkeys(row[setting] for row in setting_results))
    averages = [
        np.mean([row["result"] for row in setting_results if row[setting] == choice])
        for choice in choices
    ]
    ax.bar(choices, averages)
    ax.set_title(setting)
    ax.set_ylabel("average tasks")
    ax.tick_params(axis="x", rotation=20)
fig.suptitle("Average result for each choice")
fig.tight_layout()
plt.show()

# %% [markdown]
# A before-and-after question uses two lists. The first item in `before` belongs to the
# first item in `after`, so the lists must stay in the same subject order. This example
# measures minutes needed to complete a small task. Because lower is better, the goal is
# `"lower"`.

# %%
before = [42, 38, 45, 40, 41]
after = [35, 36, 39, 37, 38]
print(compare_before_after(before, after, goal="lower"))

# %%
fig, ax = plt.subplots()
for old, new in zip(before, after):
    ax.plot(["before", "after"], [old, new], color="0.65", marker="o")
ax.set_ylabel("minutes")
ax.set_title("One line per subject")
plt.show()

# %% [markdown]
# ## Answer
#
# The answer from each function is intentionally short. It says which option looks better,
# how large the observed difference is and how much confidence the collected observations
# support. It does not promise that the same difference will appear every time.
#
# If the answer is **clear**, the data support a practical decision, provided the change is
# safe and the difference is worth the effort. If it is **likely**, the result is promising
# but a few more observations would make the decision easier. If it is **unsure**, do not
# call the options equal: collect more observations or decide that the possible difference
# is too small to matter.

# %% [markdown]
# ## What to do next
#
# Replace the example values with your own. Write down the question, the measurement and
# what would count as a worthwhile difference before you start. Try each option several
# times, keep other important conditions similar, and record ordinary as well as excellent
# days.
#
# You can also record the results in a spreadsheet first and copy the columns into a
# dictionary or list later. The important part is the order: each value must belong to the
# option or subject named by its key or position. Do not remove difficult days just because
# they make the answer less tidy. Missing or selected results can make an option look
# better than it really is.
#
# If the result is useful and the change is easy to reverse, try it during ordinary life
# for a week and see whether the benefit is noticeable outside the experiment. If the
# result matters for health, money or safety, use a stronger design and ask a qualified
# professional to review the question and the measurements.
#
# You can open this notebook in Google Colab after the project is available on GitHub:
# [Open the quickstart in Google Colab](https://colab.research.google.com/github/JEstebanMejiaV/doe4all/blob/main/docs/notebooks/12-personal-quickstart.ipynb).
# In Colab, run `%pip install "doe4all[plots]"` once if the package is not already
# installed. Then edit the data cells and run them again.
#
# ### For curious readers
#
# The answer hides the method, intervals and p-values on purpose. They are useful in a
# formal report, but they are not needed to make a small everyday decision. The main
# `doe4all` modules expose that deeper analysis when you need it.
