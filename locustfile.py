"""Load test for the prediction API.

Run with ``locust --headless -u 20 -r 10 -t 30s --host http://127.0.0.1:8000``. Requests are
written to the prediction log like any other traffic, so clear it before a drift check.
"""

import random

from locust import HttpUser, between, task

from src.config import get_settings
from src.data.preprocess import FEATURE_COLUMNS
from src.monitoring.simulator import load_source_rows

PAYLOADS: list[dict[str, float]] = (
    load_source_rows(get_settings())[FEATURE_COLUMNS].head(10_000).to_dict(orient="records")
)


class FraudApiUser(HttpUser):
    """Client that mostly scores transactions and sometimes checks the service health."""

    wait_time = between(0.01, 0.05)

    @task(20)
    def predict(self) -> None:
        """Score a random transaction."""
        with self.client.post(
            "/predict", json=random.choice(PAYLOADS), catch_response=True
        ) as response:
            if not response.ok:
                response.failure(f"Status {response.status_code}")
            elif "fraud_probability" not in response.json():
                response.failure("No fraud_probability in the response")

    @task(1)
    def health(self) -> None:
        """Fail if the API is running without a model."""
        with self.client.get("/health", catch_response=True) as response:
            if not response.ok or response.json()["status"] != "ok":
                response.failure(f"Unhealthy: {response.text}")
