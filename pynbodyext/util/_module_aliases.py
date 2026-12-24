"""Keep historical Python identities for explicitly relocated scientific modules."""

import sys
from types import FunctionType, ModuleType


def same_declaration(previous: type, current: type) -> bool:
    """Recognize a class rebuilt by reload, including its already loaded alias."""
    if previous.__qualname__ != current.__qualname__:
        return False
    if previous.__module__ == current.__module__:
        return True
    module = sys.modules.get(current.__module__)
    return module is not None and sys.modules.get(previous.__module__) is module


def preserve_imports(package: str, *modules: ModuleType) -> None:
    """Publish already loaded modules under their original, flat import paths.

    Pickle and evaluated annotations use the Python name of the declaring
    object. Never rename a re-export, load another copy, or discover modules
    from the filesystem. Registration and record keys are separate contracts.
    """
    parent = sys.modules[package]
    for module in modules:
        leaf = module.__name__.rsplit(".", 1)[1]
        path = f"{package}.{leaf}"
        if sys.modules.setdefault(path, module) is not module:
            raise ImportError(f"Conflicting module at {path}")
        setattr(parent, leaf, module)
        vars(module)["__legacy_module__"] = path
        for name, obj in vars(module).items():
            if name.startswith("_") or not isinstance(obj, (type, FunctionType)):
                continue
            if obj.__module__ == module.__name__:
                obj.__module__ = path
