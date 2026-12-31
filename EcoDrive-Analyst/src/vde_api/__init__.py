"""HTTP boundary for EcoDrive engineering services.

The dependency direction is intentionally one-way: ``vde_api`` may consume
``vde_core`` contracts and services, while the Core remains framework-free.
"""

__all__ = ["app", "create_app"]


def __getattr__(name):
    # Importing shared wire schemas from an app-only installation must not
    # require FastAPI or construct an ASGI application. Preserve public exports.
    if name in __all__:
        from importlib import import_module

        return getattr(import_module(".main", __name__), name)
    raise AttributeError(name)
