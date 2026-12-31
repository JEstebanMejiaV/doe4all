# Budget optimization

The search uses the largest affordable even run count for each reading count. The cheapest target sizes the study without the spending or production cap. Check both before scheduling. The SD limit and reduction refer to the combined SD of each part result.

```python
import doe4all as doe

answer = doe.optimize_budget(budget=400, minimum_effect=1, sigma=1,
    costs=doe.PlanCosts(preparation=100, per_run=25))
assert answer.best_affordable.runs == 12
assert answer.additional_budget == 550
print(answer.options)
```

## API

::: doe4all.budget
