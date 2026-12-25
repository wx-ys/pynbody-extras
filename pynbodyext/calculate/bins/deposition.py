"""Compatibility imports for the scalar deposition query factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pynbodyext.calculate.bins._groups import query_aliases

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.deposition import (
        DepositQueries as DepositQueries,
        deposit as deposit,
        register as register,
    )

__getattr__, __dir__ = query_aliases(globals(), "deposition", ("DepositQueries", "deposit"))
