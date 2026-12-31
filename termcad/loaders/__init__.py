"""Pick a loader by file extension."""
from __future__ import annotations

import zipfile
import zlib
from pathlib import Path

from termcad.types import LoadError, Model

EXTENSIONS = (".stl", ".3mf", ".sldprt", ".sldasm", ".termcad")
MAX_FILE_BYTES = 2 * 1024 ** 3   # any file bigger than this is refused before it is read


def load(path, convert_big: bool = False) -> Model:
    """convert_big: SolidWorks only (Windows + SolidWorks): convert an assembly of more than
    solidworks.BIG_ASSEMBLY components instead of raising solidworks.ConfirmNeeded."""
    path = Path(path).expanduser()
    ext = path.suffix.lower()
    if ext not in EXTENSIONS:
        raise LoadError(f"{path.name}: unsupported file type. termcad opens {', '.join(EXTENSIONS)}.")
    if path.is_dir():
        raise LoadError(f"{path.name}: is a folder, not a file.")
    if not path.is_file():
        raise LoadError(f"{path}: no such file.")
    try:
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise LoadError(f"{path.name}: file is {size / 1024 ** 3:.1f} GB, over the "
                            f"{MAX_FILE_BYTES / 1024 ** 3:.0f} GB limit.")
        if ext == ".stl":
            from termcad.loaders.stl import load as _load
        elif ext == ".3mf":
            from termcad.loaders.threemf import load as _load
        elif ext == ".termcad":
            from termcad.loaders.termcad_file import load as _load
        else:
            from termcad.loaders.solidworks import load as _sw
            return _sw(path, convert_big=convert_big)
        return _load(path)
    except LoadError:
        raise
    except MemoryError:
        raise LoadError(f"{path.name}: too large to load into memory.") from None
    except OSError as e:
        raise LoadError(f"{path.name}: cannot read file ({e.strerror or e}).") from None
    except RecursionError:
        raise LoadError(f"{path.name}: structure is nested too deeply to open.") from None
    except RuntimeError as e:  # zipfile raises this for encrypted entries
        if "encrypted" in str(e):
            raise LoadError(f"{path.name}: file is password-protected.") from None
        raise LoadError(f"{path.name}: file is damaged or not a valid {ext[1:].upper()} file ({e}).") from None
    except NotImplementedError as e:  # e.g. an unsupported zip compression method
        raise LoadError(f"{path.name}: uses a feature termcad can't read ({e}).") from None
    except (ValueError, KeyError, IndexError, OverflowError, EOFError, zipfile.BadZipFile, zlib.error) as e:
        raise LoadError(f"{path.name}: file is damaged or not a valid {ext[1:].upper()} file ({e}).") from None
