import os
from pathlib import Path


def get_project_root() -> Path:
    """Returns the absolute path to the project root directory.

    Assumes this file is located at project_root/src/utils/paths.py.
    """
    return Path(__file__).resolve().parents[2]


def get_absolute_path(relative_path: str) -> Path:
    """Converts a project-root-relative path to an absolute path.

    Args:
        relative_path: A path string relative to the project root.

    Returns:
        The absolute Path object.
    """
    return get_project_root() / relative_path
