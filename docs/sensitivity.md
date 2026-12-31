# Joint power sensitivity

The grid crosses all inputs. Compare the worst, equally weighted mean and best non-null powers at each size. Inspect failed cells before using averages. The driver ranking is descriptive and depends on the chosen ranges. Filter to one row per cell before drawing a heat map.

```python
import doe4all as doe

from doe4all import plots
grid = doe.power_sensitivity(runs=[12, 24], effects=[1, 2], sigma=[1, 1.5],
    loss_rates=[0, .1], batch_sd=[0, .5], seed=42)
print(doe.sensitivity_drivers(grid))
plots.power_heatmap(grid.query("runs == 12 and loss_rate == 0 and batch_sd == 0"))
```

## API

::: doe4all.sensitivity
