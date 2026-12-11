"""HTTP boundary for EcoDrive engineering services.

The dependency direction is intentionally one-way: ``vde_api`` may consume
``vde_core`` contracts and services, while the Core remains framework-free.
"""

from .main import app, create_app

__all__ = ["app", "create_app"]
