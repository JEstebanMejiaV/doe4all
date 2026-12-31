# Investment risk and information value

Each row combines the null with one improvement scenario. The prior is the probability of a real benefit before observing the study. Costs other than margin are paid up front. ROI divides expected NPV by expected investment including delay and implementation. Payback measures when expected discounted cash recovers costs, with infinity for no recovery within the horizon. EVSI compares optimal decisions with and without a binary signal. EVPI is the perfect-information ceiling. Avoid counting lost margin a second time in error penalties.

```python
import doe4all as doe

plans = doe.compare_plans([8,12], minimum_effect=1, sigma=1, assignment_unit="part",
    budget=400, costs=doe.PlanCosts(100,25), benefit=doe.UnitBenefit(2,100,3), seed=9)
print(doe.investment_analysis(plans, prior_benefit=.6, discount_rate=.05,
    implementation_cost=100, opportunity_cost=20))
```

## API

::: doe4all.returns
