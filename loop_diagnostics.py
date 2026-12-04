"""Small timing counters and bounded, asynchronous console status output."""

from queue import Empty, Full, Queue
import threading


class LoopTiming:
    """Collect seconds in the sender; format average/maximum microseconds.

    The sender is the sole caller. ``work`` covers control/shared-state work;
    ``prepare`` covers command construction/CRC; ``write`` covers DDS writing;
    ``lateness`` is the scheduler's measured wakeup delay beyond its deadline.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0
        self.sums = [0., 0., 0., 0.]
        self.maxima = [0., 0., 0., 0.]

    def add(self, work, prepare, write, lateness):
        self.count += 1
        for index, value in enumerate((work, prepare, write, lateness)):
            self.sums[index] += value
            if value > self.maxima[index]:
                self.maxima[index] = value

    def report(self, reset=True):
        """Return ``name_us=average/maximum`` fields; reset the window by default."""
        divisor = self.count or 1
        names = ("work_us", "prepare_us", "write_us", "wake_late_us")
        text = " | ".join(
            "{}={:.1f}/{:.1f}".format(name, total / divisor * 1e6, peak * 1e6)
            for name, total, peak in zip(names, self.sums, self.maxima)
        )
        if reset:
            self.reset()
        return text


def _print_line(text):
    print(text, flush=True)


class LatestStatusPrinter:
    """Bounded asynchronous output, with important events ahead of periodic status.

    Periodic submissions replace one pending status line. Events have a separate
    16-line FIFO, so status cannot overwrite mode changes or startup confirmation.
    A full event queue drops its oldest event instead of blocking control.
    ``close`` discards periodic status, drains events when stdout permits, and
    waits only up to its timeout. ``errors``/``dropped`` are diagnostic counters.
    """

    def __init__(self, printer=None):
        self._printer = _print_line if printer is None else printer
        self._pending = Queue(maxsize=1)
        self._events = Queue(maxsize=16)
        self._wake = threading.Event()
        self._closed = threading.Event()
        self.errors = 0
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="g1-status", daemon=True)
        self._thread.start()

    def submit(self, text):
        """Queue the latest text without waiting for stdout or queue capacity."""
        return self._submit(self._pending, text)

    def submit_event(self, text):
        """Preserve ordered events independently of the replaceable status line."""
        return self._submit(self._events, text)

    def _submit(self, queue, text):
        if self._closed.is_set():
            return False
        try:
            queue.put_nowait(text)
            self._wake.set()
            return True
        except Full:
            try:
                queue.get_nowait()
                self.dropped += 1
            except Empty:
                pass  # The writer consumed it between the two queue operations.
        try:
            queue.put_nowait(text)
            self._wake.set()
            return True
        except Full:
            # Another submitter won the slot; control must still never wait.
            self.dropped += 1
            return False

    def _run(self):
        while True:
            try:
                text = self._events.get_nowait()
            except Empty:
                if self._closed.is_set():
                    return
                try:
                    text = self._pending.get_nowait()
                except Empty:
                    self._wake.wait(.1)
                    self._wake.clear()
                    continue
            try:
                self._printer(text)
            except Exception:
                self.errors += 1

    def close(self, timeout=.2):
        self._closed.set()
        try:
            self._pending.get_nowait()
        except Empty:
            pass
        self._wake.set()
        self._thread.join(max(0., timeout))
