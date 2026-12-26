"""Code fragments for cold import probes in subprocesses."""

INTERRUPT = """
from importlib.machinery import PathFinder
class Broken:
    def find_spec(self, name, path, *args):
        if name == owner:
            spec = PathFinder.find_spec(name, path)
            execute = spec.loader.exec_module
            def fail(mod):
                execute(mod)
                raise ImportError("after registration")
            spec.loader.exec_module = fail
            return spec
hook = Broken()
sys.meta_path.insert(0, hook)
for _ in range(2):
    try:
        action()
    except ImportError as exc:
        assert "after registration" in str(exc)
    else:
        raise AssertionError("used stale registration after failed import")
    assert owner not in sys.modules
sys.meta_path.remove(hook)
"""
