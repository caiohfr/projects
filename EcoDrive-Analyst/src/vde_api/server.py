"""Installed server entry point. Repository and ML trust belong to the server."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository", required=True, type=Path, help="Existing server-owned SQLite database (read only)."
    )
    parser.add_argument(
        "--trusted-ml-root", type=Path, help="Trusted root containing models/ with approved artifact and manifest."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    import uvicorn
    from .main import create_app
    from .repository import ApiDependencies, ReadOnlySqliteRepository

    uvicorn.run(
        create_app(
            dependencies=ApiDependencies(
                repository=ReadOnlySqliteRepository(args.repository),
                trusted_ml_root=args.trusted_ml_root,
            )
        ),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
