"""Relative path helpers for the LyapMatch open-source package."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the root directory of the open-source LyapMatch project."""
    return Path(__file__).resolve().parent.parent


def certificates_dir() -> Path:
    """Return the directory containing frozen certificates."""
    return project_root() / "certificates"


def data_dir() -> Path:
    """Return the directory containing frozen experimental data."""
    return project_root() / "data"


def outputs_dir(*, create: bool = True) -> Path:
    """Return the output directory for generated figures and tables."""
    out = project_root() / "outputs"
    if create:
        out.mkdir(parents=True, exist_ok=True)
    return out
