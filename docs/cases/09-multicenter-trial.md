# Case 9: A multicenter trial with a baseline measurement

**The problem.** A blood pressure trial compares a control and two drugs. 120
patients are recruited in six clinics. Systolic pressure is measured at the start
(baseline) and after eight weeks. Two features need handling: patients with a
higher baseline tend to fall further (regression to the mean), and patients of the
same clinic resemble each other.

```python
import numpy as np
import pandas as pd
import doe4all as d

rng = np.random.default_rng(99)
```

## 1. Plan the size

Say the three arms differ in mean change by about 4 mmHg (standard deviation of the
arm means) against a patient-to-patient standard deviation of 8 after adjusting
for baseline. Cohen's *f* is the ratio.

```python
f = 4.0 / 8.0
per_arm = d.sample_size_anova(effect_size=f, k=3, alpha=0.05, power=0.80)
print(f"effect size f = {f:.2f}: {per_arm} patients per arm for 80% power")
```

Forty per arm (120 in all) is comfortably above this, which leaves room for
dropouts.

## 2. The data

Arms are named so that the control sorts first alphabetically, which makes it the
reference level in every model.

```python
arms = ["control", "drug_a", "drug_b"]
n = 120
trial = pd.DataFrame(
    {
        "arm": np.repeat(arms, 40),
        "site": rng.choice([f"clinic_{i}" for i in range(1, 7)], n),
        "baseline": rng.normal(152, 12, n),
    }
)
site_effect = {s: rng.normal(0, 2.5) for s in trial["site"].unique()}
arm_effect = {"control": -3.0, "drug_a": -9.0, "drug_b": -12.0}
trial["change"] = (
    trial["arm"].map(arm_effect)
    - 0.35 * (trial["baseline"] - 152)               # regression to the mean
    + trial["site"].map(site_effect)
    + rng.normal(0, 8, n)
)
print(trial.groupby("arm")[["baseline", "change"]].agg(["mean", "std"]).round(1))
```

## 3. Unadjusted analysis

```python
print(d.anova(trial, "change", ["arm"]))
```

This ignores the baseline. The comparison is valid, but the baseline explains a
large part of the spread, and leaving it in the error term wastes precision.

## 4. Adjust for the baseline (ANCOVA)

```python
print(d.ancova(trial, "change", ["arm"], ["baseline"]))
```

Compare the residual mean square with the unadjusted analysis: it falls
because the baseline now absorbs its share. The arm effect is tested with the
smaller error, so the evidence is stronger from the same patients.

ANCOVA assumes the baseline relationship is the same in every arm. Test that
before you rely on it:

```python
print(d.homogeneity_of_slopes(trial, "change", "arm", "baseline"))
```

A large p-value supports using one common slope. A small one means the drug effect
depends on the baseline (for example, a drug that works only in the most
hypertensive patients), and the analysis should report effects at several baseline
values instead of one number.

The adjusted means compare the arms at the same, average baseline:

```python
print(d.adjusted_means(trial, "change", "arm", "baseline").round(2))
```

## 5. Account for the clinic

Patients in the same clinic share staff, equipment and local population. A
mixed model treats the clinic as a random effect and still adjusts for baseline.

```python
mixed = d.mixed_model(trial, "change", "arm + baseline", random=["site"])
print(mixed.summary())
```

Read the `arm[drug_a]` and `arm[drug_b]` coefficients as the mean change *relative
to the control*, after adjusting for baseline and clinic. The variance components
show how much of the variation comes from clinics compared with patients. If the
clinic variance is close to zero, the clinic can be dropped; if it is
noticeable, ignoring it would have made the standard errors too small.

```python
effects = mixed.fixed_effects.loc[["arm[drug_a]", "arm[drug_b]"]]
low = effects["estimate"] - 1.96 * effects["std_error"]
high = effects["estimate"] + 1.96 * effects["std_error"]
print(pd.DataFrame({"effect": effects["estimate"], "low": low, "high": high}).round(1))
```

Use the intervals in the report: the clinical question is how many mmHg the drug
lowers pressure, not only whether the p-value is small. If you also compare the
two drugs with each other, adjust the p-values for the number of comparisons
(`d.adjust_pvalues`).
