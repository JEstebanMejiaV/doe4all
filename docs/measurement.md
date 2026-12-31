# Measurement system optimization

Every part is independently assigned. Compare a common panel across all parts with independent panels for each part. The required SD reduction is a fraction of the current repeatability SD. Missing values indicate an unattainable target with that configuration. A negative price ceiling means the upgraded option is already more expensive before buying the instrument. An undefined ceiling means the comparison lacks a qualifying alternative. Recommendations minimize cost among feasible target-achieving choices.

```python
import doe4all as doe

import pandas as pd
data = pd.DataFrame([(p, o, p + o + e) for p in range(5) for o in range(2)
    for e in (-1, 1)], columns=["part", "op", "y"])
gauge = doe.gauge_rr(data, "y", "part", "op")
grid = doe.optimize_measurement(gauge, runs=[12, 24], readings=[1, 2, 3],
    operators=[1, 2], minimum_effect=3, budget=500, instrument_cost=60,
    costs=doe.PlanCosts(per_run=10, per_reading=2))
print(grid[grid.recommended])
```

## API

::: doe4all.measurement
