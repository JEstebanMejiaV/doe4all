# Adaptive power simulation

Use the same analysis callback and alpha as at closeout. Under effect zero the rejection rate estimates type I error. Positive effects estimate power. Repeat a selected design with a fresh seed for independent validation. Stopping uses an exact binomial interval with a Bonferroni correction for all scheduled looks. Worker threads require a thread-safe callback that uses only its supplied generator. Validation failures count against operational power. Inspect the cause histogram before relying on the result.

```python
import doe4all as doe

from functools import partial
study = partial(doe.simulate_trial, runs=24, effect=1, unit_sd=.4,
    distribution="t", readings=2, loss_rates=(.05, .1))
print(doe.simulate_studies(study, seed=15, workers=2, batch_size=50,
    half_width=.1, max_sim=200))
```

## API

::: doe4all.adaptive
