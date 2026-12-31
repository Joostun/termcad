"""Make text from files safe to show in a terminal.

    clean(text) -> str

File names, notes, feature names, metadata and error messages that quote them can contain control
characters. ESC (and the C1 control CSI, U+009B) starts terminal escape sequences that can move the
cursor, change the window title, write to the clipboard or worse. clean() removes every C0 control
(U+0000-U+001F, which includes ESC), DEL (U+007F) and every C1 control (U+0080-U+009F). Tab, newline
and carriage return become one space each, so words stay apart. Everything else is kept as is.
Anything that is not a str is converted with str() first.
"""
from __future__ import annotations

import re

_SPACE = re.compile(r"[\t\n\r]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean(text) -> str:
    if not isinstance(text, str):
        text = str(text)
    return _CONTROL.sub("", _SPACE.sub(" ", text))
