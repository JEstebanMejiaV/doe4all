# Planning validation and benchmarks

Choose checks before inspecting the validation seed. The first case tests whether nominal power survives losses and noise. The benchmark compares independent parts, paired blocks and three runs per tray. Timings are local medians including sizing and five scenarios. Compare machines or releases under identical settings. A failed target under stress is a design limitation. Check analytical agreement and null calibration separately.

```python
import doe4all as doe

plans = doe.compare_plans([12,34], minimum_effect=1, sigma=1, assignment_unit="part",
    costs=doe.PlanCosts(100,25), budget=950, n_sim=0, seed=42)
validation = doe.validate_plans(plans, seed=123)
print(validation[["runs","scenario","rejection_rate","coverage","passed","issues"]])
print(doe.benchmark_planning(n_sim=500, repeats=2))
```

## API

::: doe4all.validation
