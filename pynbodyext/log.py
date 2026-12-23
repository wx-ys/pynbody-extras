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
        """Suppress consecutive records matching the previous module, level, message and arguments."""
        current_log = (record.module, record.levelno, record.msg, record.args)
        if current_log != getattr(self, "last_log", None):
            self.last_log = current_log
            return True
        return False


class BlankLineFormatter(logging.Formatter):
    def format(self, record):
        """Preserve an empty log message without arguments as a blank line."""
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
        """Apply the log level's colour to the formatted message when colour output is enabled."""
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
    """Set the minimum severity of the shared pynext logger.

    Parameters
    ----------
    level : int or str, optional
        Numeric logging level or a name such as DEBUG, INFO, WARNING, ERROR or CRITICAL.
        Names are case insensitive. The default is INFO.

    Returns
    -------
    None
        Updates the package logger in place.

    See Also
    --------
    set_format : Show the severity in console output.

    Notes
    -----
    A handler can impose its own higher threshold. Unknown level names raise ValueError.
    Save and restore the previous level when a change should apply only to one analysis.

    Examples
    --------
    >>> import logging
    >>> from pynbodyext.log import logger, setlevel
    >>> previous = logger.level
    >>> setlevel("warning")
    >>> assert logger.level == logging.WARNING
    >>> setlevel(previous)
    """
    if isinstance(level, str):
        level = level.upper()
        if hasattr(logging, level):
            level = getattr(logging, level)
        else:
            raise ValueError(f"Unknown logging level: {level}")
    logger.setLevel(level)


def set_color(enabled: bool = True, palette: dict | None = None) -> None:
    """Set ANSI colors and restore compact formatting on the package stream handlers.

    Parameters
    ----------
    enabled : bool or None, optional
        Force color on by default or off with False. None selects automatic terminal
        detection.
    palette : dict or None, optional
        Level-to-color mapping. A nonempty mapping applies overrides to the default ANSI
        palette. Empty or absent mappings retain existing overrides.

    Returns
    -------
    None
        Updates shared color settings and resets the stream format.

    See Also
    --------
    set_format : Choose the final format after changing color settings.

    Notes
    -----
    Colors affect formatting only. The setting applies across the process, including
    existing stream handlers. Automatic detection checks standard output. Disable color for
    plain text logs.

    Examples
    --------
    Use the default package stream handler.

    >>> import logging
    >>> from pynbodyext.log import logger, set_color
    >>> set_color(False)
    >>> record = logging.LogRecord("pynext", logging.INFO, "demo.py", 1, "done", (), None)
    >>> assert logger.handlers[0].format(record) == "pynext: done"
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
    style : {'compact', 'level', 'time'}, optional
        Preset controlling whether severity and time are shown. The default is compact.
    fmt : str or None, optional
        Explicit percent-style logging template overriding the named style.

    Returns
    -------
    None
        Replaces formatters on the package logger's stream handlers.

    See Also
    --------
    set_color : Control color and reset the stream style.
    setlevel : Set the logger severity threshold.

    Notes
    -----
    A custom format takes precedence. An unknown preset without an explicit template raises
    ValueError. Set colors before choosing the final template.

    Examples
    --------
    Use the default package stream handler.

    >>> import logging
    >>> from pynbodyext.log import logger, set_color, set_format
    >>> set_color(False)
    >>> set_format("level")
    >>> record = logging.LogRecord("pynext", logging.INFO, "demo.py", 1, "done", (), None)
    >>> assert logger.handlers[0].format(record) == "pynext [INFO]: done"
    """
    format_string = fmt if fmt is not None else _formats.get(style)
    if format_string is None:
        raise ValueError(f"Unknown log format style: {style!r}")
    for h in logger.handlers:
        if isinstance(h, logging.StreamHandler):
            h.setFormatter(ColoredFormatter(format_string))
