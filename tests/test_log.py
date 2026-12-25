"""Logging defaults and updates, isolated from the process-wide package logger."""

import ast
import inspect
import logging

import pytest

from pynbodyext import log


@pytest.fixture
def logger(monkeypatch):
    local = logging.Logger("pynext")
    monkeypatch.setattr(log, "logger", local)
    monkeypatch.setattr(log, "_config", log._config.copy())
    monkeypatch.setattr(log, "_color_palette", log._color_palette.copy())
    return local


def _format(handler, level=logging.INFO):
    return handler.format(logging.LogRecord("pynext", level, __file__, 1, "value=%s", (42,), None))


def test_compact_template_is_declared_once():
    assert not {"ufstring", "cfstring"} & vars(log).keys()
    tree = ast.parse(inspect.getsource(log))
    definitions = [
        node.lineno for node in ast.walk(tree) if isinstance(node, ast.Constant) and node.value == log._formats["compact"]
    ]
    assert len(definitions) == 1, f"Repeated compact template at lines {definitions}"


def test_color_switch_restores_compact_format_on_streams_only(logger):
    first = log._ensure_handler()
    assert log._ensure_handler() is first
    assert _format(first) == f"{log.Fore.GREEN}pynext: value=42{log.Style.RESET_ALL}"
    second = logging.StreamHandler()
    other = logging.NullHandler()
    logger.addHandler(second)
    logger.addHandler(other)
    log.set_format("level")
    assert _format(first) == _format(second) == f"{log.Fore.GREEN}pynext [INFO]: value=42{log.Style.RESET_ALL}"
    log.set_color(False)
    assert _format(first) == _format(second) == "pynext: value=42"
    log.set_format("ignored", fmt="> %(message)s")
    with pytest.raises(ValueError, match="Unknown log format style"):
        log.set_format("unknown")
    assert _format(first) == _format(second) == "> value=42"
    assert other.formatter is None


def test_palette_replacement_starts_from_defaults_and_keeps_existing_formatters_live(logger):
    formatter = log._ensure_handler().formatter
    record = logging.LogRecord("pynext", logging.INFO, __file__, 1, "value", (), None)
    log.set_color(palette={logging.INFO: "custom "})
    log.set_color(palette={})
    assert formatter.format(record) == f"custom pynext: value{log.Style.RESET_ALL}"
    log.set_color(palette={logging.WARNING: "warning "})
    assert formatter.format(record) == f"{log.Fore.GREEN}pynext: value{log.Style.RESET_ALL}"
    assert _format(logger.handlers[0], logging.WARNING) == f"warning pynext: value=42{log.Style.RESET_ALL}"
