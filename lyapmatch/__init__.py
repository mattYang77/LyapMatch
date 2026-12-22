"""Figure and table scripts for the LyapMatch manuscript (GFM and GFL converter systems)."""

from __future__ import annotations

from . import models, visualization
from .paths import certificates_dir, data_dir, outputs_dir, project_root

__version__ = "1.2.0"

__all__ = ["__version__", "models", "visualization", "project_root", "certificates_dir", "data_dir", "outputs_dir"]
