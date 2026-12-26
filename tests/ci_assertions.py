"""Assertions shared by the CI corruption checks and their regression tests."""

import re
from collections.abc import Callable


def assert_rejected(operation: Callable[[], object], *, match: str = r"^CRC-32 invalido\b") -> None:
    """Require the decoder's ValueError, never an assertion or unrelated failure.

    CRC-checked decoding reports a checksum mismatch with ValueError. A normal return
    must fail *outside* the exception handler, so the assertion cannot catch
    itself and turn acceptance into a passing corruption test.
    """
    try:
        operation()
    except ValueError as exc:
        if re.search(match, str(exc)) is None:
            raise AssertionError(f"Expected rejection matching {match!r}, got {exc!r}") from exc
        return
    raise AssertionError("Corrupted input was accepted by the decoder")
