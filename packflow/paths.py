"""Where the user's data lives: never in the program folder."""
from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    chosen = os.environ.get("PACKFLOW_HOME")
    base = Path(chosen) if chosen else Path(os.environ["LOCALAPPDATA"]) / "PackingListAutoflow"
    return _made(base.absolute())


def inbox() -> Path:
    return _made(home() / "Inbox")


def phone_photos() -> Path:
    """Photos from phones, until they are put into their batch."""
    return _made(home() / "Phone photos")


def batch(number: int) -> Path:
    return _made(home() / "Batches" / f"{number:04d}")


def learning() -> Path:
    """Finished sheets, packed for the training of the readers."""
    return _made(home() / "For training")


def logs() -> Path:
    return _made(home() / "Logs")


def database() -> Path:
    return home() / "packflow.db"


def settings() -> Path:
    return home() / "settings.json"


def printout(sheet: int) -> Path:
    """The page that the ERP prints for a packing list that was entered."""
    return _made(home() / "Prints") / f"{sheet}.html"


def orders() -> Path:
    """The ERP's order numbers and styles as they were last seen."""
    return home() / "orders.json"


def free_name(folder: Path, name: str) -> Path:
    """A path in the folder that does not exist yet: photo.jpg, photo (2).jpg, ..."""
    path, n = folder / name, 1
    while path.exists():
        n += 1
        path = folder / f"{Path(name).stem} ({n}){Path(name).suffix}"
    return path


def _made(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
