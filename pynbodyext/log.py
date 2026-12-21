"""Configure the package logger, duplicate filtering and console formatting."""

import logging
import sys

logger = logging.getLogger("pynext")

# Expose names for import *
__all__ = ["logger", "setlevel", "set_color", "set_format"]


class DuplicateFilter(logging.Filter):
    """A filter that removes duplicated successive log entries."""

    # https://stackoverflow.com/questions/44691558/suppress-multiple-messages-with-same-content-in-python-logging-module-aka-log-co
    def filter(self, record):
        current_log = (record.module, record.levelno, record.msg, record.args)
        if current_log != getattr(self, "last_log", None):
            self.last_log = current_log
            return True
        return False


class BlankLineFormatter(logging.Formatter):
    def format(self, record):
        if record.msg == "" and not record.args:  # blank line
            return ""
        return super().format(record)


class _Ansi:
    RESET = "\033[0m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    GREEN = "\033[32m"
    CYAN = "\033[36m"
    MAGENTA = "\033[35m"
    BLUE = "\033[34m"


class Fore:
    RED = _Ansi.RED
    YELLOW = _Ansi.YELLOW
    GREEN = _Ansi.GREEN
    CYAN = _Ansi.CYAN
    MAGENTA = _Ansi.MAGENTA
    BLUE = _Ansi.BLUE


class Style:
    RESET_ALL = _Ansi.RESET


_formats = {
    "compact": "%(name)s: %(message)s",
    "level": "%(name)s [%(levelname)s]: %(message)s",
    "time": "%(name)s [%(levelname)s] %(asctime)s: %(message)s",
}
# Historical module-level names used by direct imports.
ufstring = cfstring = _formats["compact"]


def _default_palette() -> dict[int, str]:
    return {
        logging.DEBUG: Fore.CYAN,
        logging.INFO: Fore.GREEN,
        logging.WARNING: Fore.YELLOW,
        logging.ERROR: Fore.RED,
        logging.CRITICAL: Fore.MAGENTA,
    }


_config = {"colors_enabled": True}
_color_palette = _default_palette()


class ColoredFormatter(BlankLineFormatter):
    """Formatter that injects color codes into the formatted message based on level."""

    def __init__(self, fmt=None, use_colors=None):
        super().__init__(fmt)
        self._use_colors = use_colors

    def _colors_on(self):
        # determine final on/off: explicit override -> use it; else auto-detect TTY
        enabled = _config.get("colors_enabled")
        if enabled is not None:
            return bool(enabled)
        if self._use_colors is not None:
            return bool(self._use_colors)
        try:
            return getattr(sys.stdout, "isatty", lambda: False)()
        except Exception:
            return False

    def format(self, record):
        base = super().format(record)
        if not self._colors_on():
            return base
        color = _color_palette.get(record.levelno, "")
        reset = getattr(Style, "RESET_ALL", _Ansi.RESET)
        return f"{color}{base}{reset}"


# configure logger defaults (safe to call multiple times)
def _ensure_handler():
    # avoid adding duplicate stream handlers if module reloaded
    for h in logger.handlers:
        if isinstance(h, logging.StreamHandler):
            return h
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColoredFormatter(ufstring))
    logger.addHandler(handler)
    return handler


logger.setLevel(logging.INFO)
logger.addFilter(DuplicateFilter())
_ensure_handler()

# Public API functions


def setlevel(level: int | str = logging.INFO) -> None:
    """
    Set the logger level.

    Parameters
    ----------
    level : int, optional
        Logging level to set for the logger. Valid values are:
            - logging.DEBUG: 10
            - logging.INFO: 20
            - logging.WARNING: 30
            - logging.ERROR: 40
            - logging.CRITICAL: 50
        Default is logging.INFO.
    """
    if isinstance(level, str):
        level = level.upper()
        if hasattr(logging, level):
            level = getattr(logging, level)
        else:
            raise ValueError(f"Unknown logging level: {level}")
    logger.setLevel(level)


def set_color(enabled: bool = True, palette: dict | None = None) -> None:
    """
    Set colors and restore the compact format on all stream handlers.

    Parameters
    ----------
    enabled : bool or None, optional
        True (default) to force colors on, False to force off,
        None to auto-detect TTY.
    palette : dict or None, optional
        A nonempty mapping replaces previous overrides on top of the defaults.
        Color codes can come from `colorama.Fore` or raw ANSI strings.
    """
    _config["colors_enabled"] = enabled

    if palette:
        _color_palette.clear()
        _color_palette.update(_default_palette())
        _color_palette.update(palette)

    set_format(fmt=ufstring)


def set_format(style: str = "compact", fmt: str | None = None) -> None:
    """Set the stream formatter used by the pynbodyext logger.

    Parameters
    ----------
    style:
        One of ``"compact"``, ``"level"`` or ``"time"``.
    fmt:
        Optional explicit logging format string. When provided, it overrides
        ``style``.
    """
    format_string = fmt if fmt is not None else _formats.get(style)
    if format_string is None:
        raise ValueError(f"Unknown log format style: {style!r}")
    for h in logger.handlers:
        if isinstance(h, logging.StreamHandler):
            h.setFormatter(ColoredFormatter(format_string))
