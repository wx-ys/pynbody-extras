"""Numerical method choices shared by optional gravity and analysis callers.

Keep the vocabulary importable during recipe construction on installations
without the native extension. No solver or particle state is held here.
"""

ISOLATED = ("direct", "tree", "fmm")
EWALD = ("ewald", "tree_ewald", "fmm_ewald")
HYBRID = ("p3m", "treepm", "fmmpm")
MESH = ("pm", *HYBRID)
PERIODIC = (*EWALD, *MESH)
FMM = ("fmm", "fmm_ewald", "fmmpm")
EXPANSIONS = ("tree_ewald", "treepm", *FMM)


def check_order(method: str, multipole_order: int, *, isolated: bool = False) -> None:
    """Check the physical problem before opening a snapshot or a native solver."""
    from pynbodyext.util._integers import is_integer

    choices = ISOLATED if isolated else (*ISOLATED, *PERIODIC)
    if not isinstance(method, str) or method not in choices:
        raise ValueError(f"method must be one of {', '.join(choices)}.")
    minimum = 2 if method in EXPANSIONS else 0
    if not is_integer(multipole_order, minimum) or multipole_order > 5:
        raise ValueError(f"multipole_order must be between {minimum} and 5.")
