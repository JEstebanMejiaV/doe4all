# %% [markdown]
# # Case 11: Strength training experiments anyone can run
#
# | | |
# | --- | --- |
# | **Field** | Everyday life, fitness, the gym |
# | **Question** | Which warm-up gives more push-ups? Do longer rests or music help my squats? Did eight weeks of training raise my friends' bench press? |
# | **Methods** | Randomized comparison, two-setting combination experiment, before-and-after measurement, all through the plain-language `doe4all.personal` module |
# | **Library functions** | `how_many_trials`, `plan_comparison`, `plan_combinations`, `plan_before_after`, `Plan.record`, `Plan.save`, `load_plan`, `Plan.analyze`, `Verdict.chart` |
# | **Runs in** | about 5 seconds |
#
# ## Background
#
# People who lift weights try new ideas all the time: a different warm-up, a longer rest
# between sets, a playlist, a new programme. Most of these ideas are judged by feel after
# one or two sessions. That is a poor test, because performance changes from day to day
# for reasons that have nothing to do with the idea: sleep, food, stress, the time of day.
# A difference of two or three repetitions between two sessions is normal even when
# nothing changed.
#
# A small, planned experiment does much better, and it does not need any statistics
# training. The module `doe4all.personal` is written for exactly this. You describe the
# options in your own words, it tells you in which order to try them, you write down what
# happened, and it answers in plain English with one of three confidence words:
#
# * **clear**: the difference is very unlikely to be a fluke of day-to-day variation;
# * **likely**: probably real, but a few more sessions would make sure;
# * **unsure**: the results cannot tell the options apart yet. The answer then says how
#   many more sessions would probably settle it.
#
# This notebook follows one lifter through three experiments:
#
# 1. **Warm-up comparison.** Jump rope or dynamic stretching before a push-up test?
# 2. **Combinations.** Rest of 60 s or 120 s between sets, with or without music, measured
#    by the total number of squat repetitions in four sets.
# 3. **Before and after.** Ten friends follow the same eight-week programme; did their
#    bench press go up?
#
# > **Simulated data, not advice.** The numbers below are **simulated**, with a known
# > truth, so that you can check that the answers find what is really there. This
# > notebook shows how to *plan and read* a personal experiment. It is **not medical,
# > training or professional advice**. Talk to a qualified professional before changing
# > how you train, and stop any exercise that causes pain.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import pathlib
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from doe4all.personal import (
    how_many_trials,
    load_plan,
    plan_before_after,
    plan_combinations,
    plan_comparison,
)

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)
rng = np.random.default_rng(2024)  # only used to simulate the gym

# %% [markdown]
# ## 0. How many sessions should I plan?
#
# Before planning, it helps to know how many sessions each option needs. You only have to
# give two numbers, both in the units of your result (here, push-ups):
#
# * the **smallest difference you would care about**. Our lifter says a warm-up that gives
#   3 more push-ups is worth switching to;
# * the **typical variation** from one session to the next. From a training diary, the
#   lifter's push-up count usually moves by about 2 between ordinary days.

# %%
suggestion = how_many_trials(noticeable_difference=3, typical_variation=2)
print(suggestion.explanation)

# %% [markdown]
# The suggestion is a guide, not a rule. More sessions catch smaller differences; fewer
# sessions risk an "unsure" answer. The lifter follows it and plans **9 sessions per
# warm-up**, 18 in total, about six weeks of three push-up days.
#
# ## 1. Which warm-up gives more push-ups?
#
# ### The plan
#
# `plan_comparison` takes the options in your own words and the number of sessions for
# each. It mixes up the order at random. This matters: if you did all the jump-rope days
# first and all the stretching days later, any change in fitness, season or motivation
# over those weeks would be mixed up with the warm-up. The `seed` only makes the random
# order repeatable, so this notebook gives the same plan every time.

# %%
warmup = plan_comparison(
    ["jump rope", "dynamic stretching"],
    times=9,
    question="Which warm-up gives me more push-ups?",
    seed=11,
)
print(warmup.instructions())

# %% [markdown]
# The run sheet is the table to fill in. Each row is one session: do the warm-up named in
# the `option` column, then do as many push-ups as you can with good form, and write the
# number in the `result` column.

# %%
warmup.run_sheet

# %% [markdown]
# If you prefer a spreadsheet, `save` writes the run sheet as a CSV file. You fill in the
# `result` column in Excel, LibreOffice or Google Sheets and read the file back with
# `load_plan`. Here a temporary folder stands in for your computer.

# %%
folder = pathlib.Path(tempfile.mkdtemp())
path = warmup.save(folder / "warmup.csv")
print(path.read_text())

# %% [markdown]
# ### Doing the sessions (simulated)
#
# In real life you would now train for eighteen sessions. Here a small function plays the
# lifter. In this simulated world, jump rope truly gives **3 more push-ups** on average,
# and each session varies by about 2 push-ups for no particular reason.

# %%
def push_ups(option):
    """Simulated push-up count after a warm-up (the truth: jump rope +3)."""
    boost = 3 if option == "jump rope" else 0
    return int(round(30 + boost + rng.normal(0, 2)))


results = [push_ups(option) for option in warmup.run_sheet["option"]]
print(results)

# %% [markdown]
# `record` writes the results down in the order of the run sheet, from trial 1 to the
# last trial. Numbers can be given as numbers or as text such as `"31"`.

# %%
warmup.record(results)
warmup.run_sheet

# %% [markdown]
# ### The answer
#
# `analyze` reads the results and answers. The default goal is `"higher"` (more push-ups
# are better). Printing the answer shows the conclusion, the confidence word and a small
# summary table.

# %%
verdict = warmup.analyze(goal="higher", noticeable_difference=3)
print(verdict)

# %%
ax = verdict.chart()
ax.set_title("Push-ups after each warm-up")
plt.show()

# %% [markdown]
# **How to read it.** The answer picks **jump rope** as the better warm-up and gives the
# average gap in push-ups. The confidence word says how sure we can be that the gap is not
# just day-to-day noise. The chart shows every session as a dot and the average of each
# warm-up as a black line. The two clouds of dots overlap: a good stretching day can beat
# a bad jump-rope day. That is exactly why one or two sessions cannot settle the
# question, while nine of each can. The simulated truth was a gap of 3 push-ups, and the
# estimate (about 3.4) lands close to it.
#
# **What to do next.** Use jump rope before push-up days. If the answer had been
# "unsure", the sentence at the end would say how many more sessions of each warm-up to
# add; you would add them, record all the results again and re-run `analyze`.
#
# ### For the curious: the technical details
#
# Every answer keeps the statistics behind it in `details`, for anyone who wants to check
# them or report them: the name of the method, the estimate with its 95 % interval, the
# test statistic and the p-value. You never need them to use the answer.

# %%
print(verdict.details["method"])
verdict.details["estimates"]

# %% [markdown]
# The p-value is the chance of seeing a gap at least this large if the two warm-ups were
# really the same. The confidence word comes straight from it: below 0.01 is "clear",
# below 0.05 is "likely", and anything else is "unsure".
#
# ## 2. Do longer rests or music help my squats?
#
# The lifter has two more ideas: resting **120 s** instead of **60 s** between sets, and
# training **with music**. Testing them one at a time would take two experiments. A
# *combination* experiment tests both at once: every session uses one choice of each
# setting, and the plan covers all four combinations. Each session therefore teaches us
# about both ideas, and we can also see if one idea only works together with the other.
#
# The result is the **total number of squat repetitions in four sets** with the same
# weight. `plan_combinations` takes each setting with its two choices. With `times=3`,
# each of the four combinations is done three times, so 12 sessions in random order.

# %%
squats = plan_combinations(
    {"rest": ["60 s", "120 s"], "music": ["no music", "music"]},
    times=3,
    question="Do longer rests or music give me more squat repetitions?",
    seed=5,
)
print(squats)

# %% [markdown]
# ### Doing the sessions (simulated)
#
# In this simulated world, resting 120 s truly adds **5 repetitions** to the four-set
# total, music changes **nothing**, and sessions vary by about 2.5 repetitions.

# %%
def squat_total(rest, music):
    """Simulated total squat repetitions (the truth: 120 s rest +5, music 0)."""
    gain = 5 if rest == "120 s" else 0
    return int(round(40 + gain + rng.normal(0, 2.5)))


squat_results = [
    squat_total(row["rest"], row["music"]) for _, row in squats.run_sheet.iterrows()
]
squats.record(squat_results)
squats.run_sheet

# %%
squat_verdict = squats.analyze(goal="higher")
print(squat_verdict)

# %%
ax = squat_verdict.chart()
plt.show()

# %% [markdown]
# **How to read it.** The answer splits the settings into two groups. Under "What changes
# the result", **rest** appears: 120 s gives more repetitions than 60 s, and the size of
# the gap is the average over all sessions with each rest, whatever the music. Under
# "What makes no clear difference", **music** appears with its small gap. The simulated
# truth was a gain of 5 repetitions for the longer rest and none for music; the estimates
# (about 3.8 and 1.2) are within the usual noise of twelve sessions. The chart shows the
# average result of each choice of each setting side by side. The bars start at zero, so
# a gap of a few repetitions looks small; the answer gives the sizes in numbers.
#
# "No clear difference" is not the same as "no difference at all". It means that these
# 12 sessions cannot tell the two choices apart. If you want to show that music is
# *practically* irrelevant, give a `noticeable_difference`: the answer then says
# "practically the same" only when the whole uncertainty range of the gap is smaller than
# that difference. Here that would need more sessions.
#
# The answer also names the best combination you tried. With only three sessions per
# combination, treat it as a hint and prefer the setting-by-setting conclusions, which
# use all twelve sessions each. Here the best combination happens to be "no music", but
# the music part of it is chance: music has no clear effect.
#
# **What to do next.** Rest 120 s between sets; play music or not, as you like.
#
# ## 3. Did eight weeks of training raise the bench press?
#
# Ten friends follow the same eight-week programme. Each one tests the heaviest weight
# they can bench press for **5 repetitions**, before the programme and again after it.
# Because every person is compared with themselves, the large differences in strength
# between people do not hide the change. `plan_before_after` takes the names of the
# people (or things) to measure.

# %%
friends = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun"]
bench = plan_before_after(
    friends, question="Did eight weeks of training raise our 5-rep bench press?"
)
print(bench.instructions())

# %% [markdown]
# ### The measurements (simulated)
#
# The friends start at quite different weights. In this simulated world the programme
# truly adds about **6 kg**, and each re-test varies by about 3 kg. Bench press weights
# are usually loaded in 2.5 kg steps, so the simulation rounds to the nearest 2.5 kg.

# %%
def to_plates(kg):
    return float(np.round(kg / 2.5) * 2.5)


start = rng.normal(62, 12, size=len(friends))
before = [to_plates(kg) for kg in start]
after = [to_plates(kg + 6 + rng.normal(0, 3)) for kg in start]
bench.record(before, after)
bench.run_sheet

# %%
bench_verdict = bench.analyze(goal="higher")
print(bench_verdict)

# %%
ax = bench_verdict.chart()
ax.set_ylabel("5-rep bench press (kg)")
plt.show()

# %% [markdown]
# **How to read it.** The answer says whether the results went up, went down or stayed
# about the same, with the average change in kilograms and the confidence word. The chart
# draws one grey line per friend from "before" to "after" and the average in red. The
# friends start between 50 and 83 kg, yet nine of the ten lines slope up and one stays
# flat: that is the visual sign of a real gain. The average gain, 5 kg, is a little below
# the simulated truth of 6 kg, a normal miss with ten people and 3 kg of re-test noise.
#
# **What it does not tell you.** A before-and-after experiment shows that the results
# changed, not *why*. Over eight weeks people also get used to the test itself, sleep or
# eat differently, or simply try harder the second time. To separate the programme from
# those effects, you would need a second group that does not follow the programme,
# measured at the same times, and a fair (random) choice of who follows it. That is a
# comparison experiment, which `plan_comparison` plans for you.
#
# **What to do next.** Keep the programme, and re-test in another eight weeks to see if
# the gain continues.
#
# ## Reading the files back
#
# The spreadsheet route works the same way for every experiment. Below, the recorded
# warm-up results are written into the CSV file saved earlier, as you would do by typing
# them into the `result` column of a spreadsheet. `load_plan` reads the file back, and
# the answer is the same as before.

# %%
filled = warmup.run_sheet.copy()
filled.to_csv(path, index=False)
again = load_plan(path)
print(again.analyze(goal="higher", noticeable_difference=3).answer == verdict.answer)

# %% [markdown]
# ## Mistakes to avoid
#
# * **Deciding after one or two sessions.** Day-to-day variation is often as large as the
#   effect you are looking for. Plan the number of sessions first with `how_many_trials`.
# * **Changing the order.** The random order protects you from slow changes in fitness or
#   motivation. Follow the run sheet, and if you miss a session, do it at the next
#   opportunity rather than skipping it.
# * **Changing several things at once without a plan.** If you start a new warm-up and a
#   new playlist the same week, you cannot tell which one helped. A combination plan
#   changes both on purpose, in a balanced way, so that each idea can be judged.
# * **Reading "unsure" as "no effect".** "Unsure" means the experiment was too small to
#   tell. Add the sessions the answer suggests, or give a `noticeable_difference` to check
#   whether the options are practically the same.
# * **Forgetting the comparison in a before-and-after study.** A gain after a programme
#   is encouraging, but without a group that did not follow it, you cannot be sure the
#   programme caused it.
#
# ## Try it yourself
#
# Pick a question from your own training and run it with the same three steps: plan,
# record, analyze. Some ideas:
#
# * Is a coffee 30 minutes before training worth it? Compare "coffee" and "no coffee" on
#   the number of pull-ups.
# * Does a pre-workout snack help? Record yes/no answers such as "finished the whole
#   workout"; the module recognizes `"yes"` and `"no"` and answers in shares, such as
#   "9 out of 10".
# * Does foam rolling reduce soreness the next day? Use a 0 to 10 soreness score with
#   `goal="lower"`, because lower is better.
#
# ```python
# from doe4all.personal import plan_comparison
#
# plan = plan_comparison(["coffee", "no coffee"], times=6, question="Does coffee help?")
# plan.save("coffee.csv")            # fill in the result column, then:
# # plan = load_plan("coffee.csv")
# # print(plan.analyze())
# ```
