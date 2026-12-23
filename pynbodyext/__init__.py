"""Extend pynbody with calculators, scientific measurements and optional result storage.

Database, StudyTable and disclose load on first access. The logger, version and disclose
are available without importing the calculation engine or SQLAlchemy.
"""

__version__ = "0.0.1"


from typing import TYPE_CHECKING, Any

from .log import logger as logger

if TYPE_CHECKING:
    from ._disclosure import disclose as disclose


def __getattr__(name: str) -> Any:
    if name == "disclose":
        from ._disclosure import disclose
        return disclose
    if name == "Database":
        from .database import Database
        return Database
    if name == "StudyTable":
        from .calculate.study.table import StudyTable
        return StudyTable
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
