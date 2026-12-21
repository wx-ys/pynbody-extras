"""Extend pynbody with calculators, scientific measurements and optional result storage.

Database and StudyTable are loaded on first access. The logger and version
are available without importing the calculation engine or SQLAlchemy.
"""

__version__ = "0.0.1"


from typing import Any

from .log import logger as logger


def __getattr__(name: str) -> Any:
    if name == "Database":
        from .database import Database
        return Database
    if name == "StudyTable":
        from .calculate.study.table import StudyTable
        return StudyTable
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
