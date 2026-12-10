"""Package version information."""

from typing import Optional


def _get_version() -> str:
    """Retrieve the package version."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("fairnovo")
    except PackageNotFoundError:
        return "0.0.1"
