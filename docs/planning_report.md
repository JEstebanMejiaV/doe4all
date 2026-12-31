# Planning reports and decisions

The decision reviews the cheapest analytically adequate plan or the most powerful affordable one. It withholds confirmation when simulation is absent, any lower power bound misses the target, a fit fails, the null rate is convincingly excessive or a scenario has negative expected net benefit. The Spanish narrative gives the missed-detection risk and additional budget. Markdown and Excel carry the underlying tables. PDF and HTML include a graphical comparison when plotting is available.

```python
import doe4all as doe

comparison = doe.compare_plans([8,12,16], budget=400, costs=doe.PlanCosts(100,25),
    minimum_effect=1, sigma=1, assignment_unit="part", seed=7)
report = doe.create_planning_report(comparison)
print(report.interpretation.summary())
report.to_markdown("planning.md")
report.to_html("planning.html")
```

## API

::: doe4all.planning_report
