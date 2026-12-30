# %% [markdown]
# # Case 11: Simple strength-training experiments
#
# | | |
# | --- | --- |
# | **Field** | Everyday life, fitness, the gym |
# | **Question** | Which warm-up gives more push-ups? Do longer rests or music help my squats? Did eight weeks of training raise my friends' bench press? |
# | **Methods** | Repeated comparison, two-setting comparison, before-and-after measurements, plain-language answers |
# | **What you need to do** | Collect repeated results in lists or small dictionaries and pass them to `doe4all.personal` |
#
# This notebook is about asking a useful question with a small amount of data. It is not a
# second statistics course. We will give `doe4all.personal` ordinary Python data and read
# the short answer it returns.
#
# > **Simulated data, not advice.** The numbers below are simulated, with a known truth,
# > so that you can check that the answers find what is really there. This notebook is
# > **not medical, training or professional advice**. Talk to a qualified professional
# > before changing how you train, and stop any exercise that causes pain.

# %% [markdown]
# ## Question
#
# The three questions are deliberately ordinary:
#
# 1. Does jump rope or dynamic stretching produce more push-ups in a short test?
# 2. Does resting for 60 or 120 seconds between squat sets matter, and does music matter?
# 3. Did an eight-week training programme raise the five-repetition bench press of ten
#    friends?
#
# These are different shapes of question, but each one can be answered with repeated
# measurements instead of a guess based on one memorable workout.

# %% [markdown]
# ## Why it matters
#
# Training performance changes from day to day. Sleep, food, stress, temperature, time of
# day and motivation can all change the number of repetitions or the weight lifted. A
# difference seen in one session may have nothing to do with the warm-up, the rest time or
# the programme.
#
# Repeating each option gives ordinary variation a chance to show itself. The comparison
# is fairer when the other parts of the workout stay as similar as possible. The examples
# below are small, so they do not prove what would happen to every lifter. They show a
# simple way to ask a question and decide what to try next.

# %% [markdown]
# ## Data
#
# `doe4all.personal` uses four small functions:
#
# * `compare_options` compares a dictionary such as `{"coffee": [7, 8, 6]}`;
# * `compare_settings` reads one dictionary per trial, with a result and two choices for
#   each setting;
# * `compare_before_after` compares two lists in the same subject order;
# * `how_many_trials` gives a starting number of repetitions when you know the smallest
#   difference you care about and the usual variation in your measurement.
#
# The functions return plain text. There is no extra object to learn and no statistical
# table to decode. The answer includes a confidence word: **clear**, **likely** or
# **unsure**. Those words describe how strongly these particular observations support the
# conclusion; they do not describe a person's ability or guarantee a future result.

# %%
import matplotlib.pyplot as plt
import numpy as np

from doe4all.personal import (
    compare_before_after,
    compare_options,
    compare_settings,
    how_many_trials,
)

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)
rng = np.random.default_rng(2024)

# %% [markdown]
# ## Experiment
#
# Before the first experiment, estimate how much data may be useful. The lifter cares
# about a difference of three push-ups and usually varies by about two push-ups between
# ordinary sessions. The result is a number, not a command: practical constraints and
# safety come first.

# %%
trials_per_warmup = how_many_trials(
    noticeable_difference=3,
    typical_variation=2,
)
print(f"Suggested repetitions per warm-up: {trials_per_warmup}")

# %% [markdown]
# ### 1. Warm-up comparison
#
# The simulated truth is that jump rope adds about three push-ups on average. Each option
# is tried nine times, and the lists below contain the result after each session. In a
# real experiment, collect the numbers yourself. Keep the push-up standard the same and
# do not choose the better warm-up after seeing only the best session.

# %%
def push_ups(option):
    boost = 3 if option == "jump rope" else 0
    return int(round(30 + boost + rng.normal(0, 2)))


warmup_results = {
    "jump rope": [push_ups("jump rope") for _ in range(9)],
    "dynamic stretching": [push_ups("dynamic stretching") for _ in range(9)],
}
print(warmup_results)

# %%
warmup_answer = compare_options(
    warmup_results,
    goal="higher",
    noticeable_difference=3,
)
print(warmup_answer)

# %%
def plot_option_results(data, title, ylabel):
    fig, ax = plt.subplots()
    positions = np.arange(len(data))
    for position, (name, values) in enumerate(data.items()):
        ax.scatter(np.full(len(values), position), values, alpha=0.8)
        ax.plot(position, np.mean(values), "_", markersize=35, color="black", linewidth=3)
    ax.set_xticks(positions, list(data))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return ax


plot_option_results(warmup_results, "Push-ups after each warm-up", "push-ups")
plt.show()

# %% [markdown]
# ### 2. Rest time and music
#
# The next question has two settings. Each squat trial uses one rest time and one music
# choice. The result is the total number of repetitions in four sets. Every complete
# combination appears three times, which gives the function repeated results for each
# combination.
#
# The simulated truth is that 120 seconds of rest adds about five repetitions to the
# total and music does nothing. The code below uses a list of small dictionaries because
# that is easy to create from a spreadsheet: one dictionary is one trial.

# %%
def squat_total(rest, music):
    rest_gain = 5 if rest == "120 s" else 0
    return int(round(40 + rest_gain + rng.normal(0, 2.5)))


squat_trials = []
for rest in ("60 s", "120 s"):
    for music in ("no music", "music"):
        for _ in range(3):
            squat_trials.append(
                {"rest": rest, "music": music, "result": squat_total(rest, music)}
            )

print(squat_trials)
squat_answer = compare_settings(squat_trials, goal="higher")
print(squat_answer)

# %%
def setting_averages(rows, setting):
    choices = list(dict.fromkeys(row[setting] for row in rows))
    return {choice: np.mean([row["result"] for row in rows if row[setting] == choice]) for choice in choices}


fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, setting in zip(axes, ("rest", "music")):
    averages = setting_averages(squat_trials, setting)
    ax.bar(list(averages), list(averages.values()))
    ax.set_title(setting)
    ax.set_ylabel("average squat repetitions")
    ax.tick_params(axis="x", rotation=20)
fig.suptitle("Average result for each squat setting")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 3. Before and after eight weeks
#
# Ten friends measure the heaviest weight they can bench press for five repetitions before
# and after the same eight-week programme. The first value in `before` belongs to the
# first value in `after`, so each person is compared with themselves.
#
# The simulated truth is an average gain of about six kilograms, with a different amount
# of improvement for each person. A before-and-after result can show that measurements
# changed, but it cannot by itself prove that the programme caused the change. Practice,
# sleep, food and familiarity with the test may also matter.

# %%
def nearest_plate(kg):
    return float(np.round(kg / 2.5) * 2.5)


starting_strength = rng.normal(62, 12, size=10)
bench_before = [nearest_plate(kg) for kg in starting_strength]
bench_after = [
    nearest_plate(kg + 6 + rng.normal(0, 3)) for kg in starting_strength
]
print("Before:", bench_before)
print("After: ", bench_after)

# %%
bench_answer = compare_before_after(
    bench_before,
    bench_after,
    goal="higher",
)
print(bench_answer)

# %%
fig, ax = plt.subplots()
for before, after in zip(bench_before, bench_after):
    ax.plot(["before", "after"], [before, after], color="0.65", marker="o")
ax.plot(
    ["before", "after"],
    [np.mean(bench_before), np.mean(bench_after)],
    color="tab:red",
    marker="o",
    linewidth=3,
    label="average",
)
ax.set_ylabel("5-rep bench press (kg)")
ax.set_title("Each line is one subject")
ax.legend()
plt.show()

# %% [markdown]
# ## Answer
#
# The three simulated answers should be read together with their measurements:
#
# * The warm-up comparison estimates the jump-rope advantage and tells us whether the
#   observed gap is clear, likely or unsure. A gap near three push-ups is worth testing
#   again rather than assuming that every session will improve by exactly three.
# * The settings comparison considers rest and music separately. Longer rest can matter
#   even when music does not. The best combination in this small dataset is only the best
#   one that was tried, not a promise that it will be best for every lifter.
# * The before-and-after comparison reports the average change and how consistently the
#   subjects moved in that direction. It describes the group, not a guaranteed gain for
#   the next person.
#
# A confidence word is not a substitute for the size of the difference. A small but clear
# difference may not be worth changing a routine, while a larger likely difference may be
# worth trying when the change is safe and easy to reverse.

# %% [markdown]
# ## What to do next
#
# For a real experiment, write the question and the measurement down before starting.
# Keep the weight, exercise technique, number of sets and testing conditions as similar as
# practical. Use the same order of measurement rules each time, and record every result,
# not only the sessions that went well.
#
# If the answer is **clear** and the change is safe, try the better option in ordinary
# training and check that the improvement matters in practice. If it is **likely**, collect
# a few more observations before making a permanent change. If it is **unsure**, do not
# read that as proof that the options are equal: repeat the experiment or decide that the
# possible difference is too small to matter.
#
# A before-and-after study is especially limited when the decision is important. A second
# group measured at the same times, with a fair assignment to the programme or comparison,
# gives a stronger test of what caused the change. A qualified coach or health professional
# can help choose safe measurements and training loads.
#
# Try the same functions on a question from your own life:
#
# ```python
# from doe4all.personal import compare_options
#
# print(compare_options({
#     "bike route": [32, 31, 34, 33],
#     "bus route": [40, 38, 42, 39],
# }, goal="lower"))
# ```
