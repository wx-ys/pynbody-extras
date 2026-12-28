"""The declarations used by the bin runtime also describe their public selections."""

import doctest
import inspect
import re

from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY


def test_registered_callbacks_own_column_documentation():
    for name, spec in DEFAULT_REGISTRY.derived_definitions().items():
        callback = spec.func
        if not callback.__module__.startswith("pynbodyext."):
            continue
        text = inspect.getdoc(callback) or ""
        for section in ("Returns", "Notes", "Examples"):
            assert f"{section}\n{'-' * len(section)}\n" in text, name


def test_factory_examples_document_their_own_signature_and_bind_a_plan():
    from pynbodyext.calculate.bins.science import query_factories

    for name, factory in query_factories().items():
        if not factory.__module__.startswith("pynbodyext.") or hasattr(factory, "__bin_factory__"):
            continue
        text = inspect.getdoc(factory) or ""
        params = text.partition("Parameters\n----------\n")[2].split("\n\n", 1)[0]
        fields = re.findall(r"^([*\w]+(?:,\s*[*\w]+)*) : ", params, flags=re.M)
        names = [item.strip().lstrip("*") for group in fields for item in group.split(",")]
        assert names == list(inspect.signature(factory).parameters), name
        for section in ("Returns", "Notes", "Examples"):
            assert f"{section}\n{'-' * len(section)}\n" in text, name
        example = doctest.DocTestParser().get_doctest(text, {}, name, factory.__module__, 0)
        result = doctest.DocTestRunner().run(example)
        assert result.attempted and not result.failed, name


def test_column_links_follow_each_factory_including_parameterized_hidden_selections():
    from pynbodyext.calculate import Bin1D
    from pynbodyext.calculate.bins._column_docs import factory_output
    from pynbodyext.calculate.bins.science import query_factories

    grid = Bin1D("rxy", nbins=1)
    aliases = {
        name: getattr(fn, "__bin_factory__", None)
        for name, fn in query_factories().items()
        if fn.__module__.startswith("pynbodyext.")
    }
    found = set()
    for name, spec in DEFAULT_REGISTRY.derived_definitions().items():
        if not spec.func.__module__.startswith("pynbodyext."):
            continue
        link = factory_output(spec.func)
        if link is None:
            assert not spec.hidden or name in aliases.values(), name
            continue
        factory, selector = link
        assert selector.startswith(factory + "(")
        assert f">>> key = grid.queries.{selector}" in spec.func.__doc__
        # Run only package-owned example selections in tests, never during discovery.
        key = eval("grid.queries." + selector, {"grid": grid})
        if isinstance(key, str):
            assert key == name and not spec.hidden
        else:
            assert key.name == name and key.version == spec.version
        found.add(factory)

    assert found == {name for name, alias in aliases.items() if alias is None}
