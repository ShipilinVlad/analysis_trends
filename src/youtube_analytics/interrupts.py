import signal
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import current_thread, main_thread
from types import FrameType


@dataclass
class InterruptionState:
    requested: bool = False


@contextmanager
def defer_interrupt(*, raise_after: bool = True) -> Iterator[InterruptionState]:
    state = InterruptionState()
    if current_thread() is not main_thread():
        yield state
        return
    previous = signal.getsignal(signal.SIGINT)
    if previous == signal.SIG_IGN:
        yield state
        return

    def remember(signum: int, frame: FrameType | None) -> None:
        state.requested = True

    signal.signal(signal.SIGINT, remember)
    try:
        yield state
    except BaseException:
        state.requested = False
        raise
    finally:
        signal.signal(signal.SIGINT, previous)
        if state.requested and raise_after:
            if callable(previous):
                previous(signal.SIGINT, None)
            else:
                raise KeyboardInterrupt
