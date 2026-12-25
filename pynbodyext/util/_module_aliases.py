"""Keep historical Python identities for explicitly relocated scientific modules."""

import sys
from importlib import import_module
from types import FunctionType, ModuleType
from typing import Any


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
        legacy_names(module.__name__)


def legacy_names(owner: str) -> None:
    """Keep pickle identities stable even when the nested module is imported first."""
    module = sys.modules[owner]
    parent, _, leaf = owner.rpartition(".")
    path = parent.rpartition(".")[0] + "." + leaf
    if sys.modules.setdefault(path, module) is module:
        setattr(sys.modules[parent.rpartition(".")[0]], leaf, module)
    vars(module)["__legacy_module__"] = path
    for name, obj in vars(module).items():
        if name.startswith("_") or not isinstance(obj, (type, FunctionType)):
            continue
        if obj.__module__ == module.__name__:
            obj.__module__ = path


class FunctionExports(ModuleType):
    """Keep a public function accessible when importlib sets its namesake submodule."""

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            isinstance(value, ModuleType)
            and name in vars(self).get("__all__", ())
            and value.__name__ == f"{self.__name__}.{name}"
        ):
            value = getattr(value, name)
        super().__setattr__(name, value)


def lazy_export(namespace: dict[str, Any], routes: dict[str, str], name: str) -> Any:
    """Import exactly the owner named by a checked, package-local export table."""
    path = routes.get(name)
    if path is None:
        raise AttributeError(f"module {namespace['__name__']!r} has no attribute {name!r}")
    module = import_module(path)
    value = module if module.__name__.rsplit(".", 1)[-1] == name and name not in vars(module) else getattr(module, name)
    namespace[name] = value
    return value


def forward(path: str, owner: str) -> None:
    """Redirect an old pickle or import without executing the owner twice."""
    module = import_module(owner)
    sys.modules[path] = module
    preserve_imports(path.rpartition(".")[0], module)
