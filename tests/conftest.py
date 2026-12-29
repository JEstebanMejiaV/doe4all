from hypothesis import HealthCheck, settings

settings.register_profile(
    "doe4all",
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.load_profile("doe4all")
