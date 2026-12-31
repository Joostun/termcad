"""Make text from files safe to show in a terminal.

    clean(text) -> str

File names, notes, feature names, metadata and error messages that quote them can contain control
characters. ESC (and the C1 control CSI, U+009B) starts terminal escape sequences that can move the
cursor, change the window title, write to the clipboard or worse. clean() removes every C0 control
(U+0000-U+001F, which includes ESC), DEL (U+007F) and every C1 control (U+0080-U+009F). Tab, newline
and carriage return become one space each, so words stay apart. Bidirectional formatting controls
(U+061C, U+200E/U+200F, U+202A-U+202E, U+2066-U+2069) are removed too: they don't send terminal commands, but
they can make a name display as something else (e.g. "evil<U+202E>lts.stl"). Everything else is kept as is.
Anything that is not a str is converted with str() first.
"""
from __future__ import annotations

import re

_SPACE = re.compile(r"[\t\n\r]")
_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def clean(text) -> str:
    if not isinstance(text, str):
        text = str(text)
    return _CONTROL.sub("", _SPACE.sub(" ", text))
