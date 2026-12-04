"""Timing accounting and backpressure checks without DDS or robot access."""

import threading
import time

from loop_diagnostics import LatestStatusPrinter, LoopTiming


def test_timing_reports_actual_average_and_peak_then_starts_new_window():
    timing = LoopTiming()
    timing.add(.0001, .0002, .0003, .0004)
    timing.add(.0003, .0002, .0001, 0.)
    expected = ("work_us=200.0/300.0 | prepare_us=200.0/200.0 | "
                "write_us=200.0/300.0 | wake_late_us=200.0/400.0")
    assert timing.report(reset=False) == expected
    assert timing.count == 2
    assert timing.report() == expected
    assert timing.count == 0
    assert timing.report() == ("work_us=0.0/0.0 | prepare_us=0.0/0.0 | "
                               "write_us=0.0/0.0 | wake_late_us=0.0/0.0")
    timing.add(.001, 0., 0., 0.)
    assert timing.report().startswith("work_us=1000.0/1000.0")


def test_slow_stdout_never_blocks_sender_or_accumulates_old_status():
    entered, release, latest_printed, submitted = (threading.Event() for _ in range(4))
    seen = []

    def slow_printer(text):
        seen.append(text)
        if text == "first":
            entered.set()
            release.wait(2.)
        elif text == "latest":
            latest_printed.set()

    printer = LatestStatusPrinter(slow_printer)
    assert printer.submit("first")
    assert entered.wait(1.)

    def sender():
        for index in range(1000):
            assert printer.submit(str(index))
        assert printer.submit("latest")
        submitted.set()

    sender_thread = threading.Thread(target=sender, daemon=True)
    sender_thread.start()
    try:
        # The output thread stays deliberately blocked throughout all submits.
        assert submitted.wait(.5)
        assert not release.is_set()
        assert printer._pending.qsize() == 1
        assert printer.dropped == 1000
        release.set()
        assert latest_printed.wait(1.)
        assert seen == ["first", "latest"]
    finally:
        release.set()
        sender_thread.join(1.)
        printer.close()


def test_close_has_bounded_wait_even_when_terminal_is_stuck():
    entered, release = threading.Event(), threading.Event()

    def stuck_printer(text):
        entered.set()
        release.wait(2.)

    printer = LatestStatusPrinter(stuck_printer)
    assert printer.submit("writing")
    assert entered.wait(1.)
    try:
        assert printer.submit("will be discarded")
        started = time.monotonic()
        printer.close(timeout=.01)
        assert time.monotonic() - started < .5
        assert printer._thread.is_alive()
        assert printer.submit("closed") is False
    finally:
        release.set()
        printer.close(timeout=1.)
    assert not printer._thread.is_alive()


def test_stdout_failure_does_not_kill_status_thread_or_propagate_to_sender():
    attempted, recovered = threading.Event(), threading.Event()

    def failing_printer(text):
        if text == "fail":
            attempted.set()
            raise BrokenPipeError("terminal disconnected")
        recovered.set()

    printer = LatestStatusPrinter(failing_printer)
    try:
        assert printer.submit("fail")
        assert attempted.wait(1.)
        assert printer.submit("next")
        assert recovered.wait(1.)
        assert printer.errors == 1
    finally:
        printer.close()


def test_events_keep_fifo_order_ahead_of_latest_periodic_status():
    entered, release, finished = (threading.Event() for _ in range(3))
    seen = []

    def slow_printer(text):
        seen.append(text)
        if text == "first":
            entered.set()
            release.wait(2.)
        elif text == "latest status":
            finished.set()

    printer = LatestStatusPrinter(slow_printer)
    assert printer.submit_event("first")
    assert entered.wait(1.)
    expected_events = ["released", "ready", "damping", "default", "policy", "stopped"]
    try:
        for event in expected_events:
            assert printer.submit_event(event)
            assert printer.submit("old status")
        assert printer.submit("latest status")
        release.set()
        assert finished.wait(1.)
        assert seen == ["first"] + expected_events + ["latest status"]
    finally:
        release.set()
        printer.close()


def test_event_queue_is_bounded_and_drops_oldest_when_stdout_is_stuck():
    entered, release, finished = (threading.Event() for _ in range(3))
    seen = []

    def slow_printer(text):
        seen.append(text)
        if text == "first":
            entered.set()
            release.wait(2.)
        elif text == "19":
            finished.set()

    printer = LatestStatusPrinter(slow_printer)
    assert printer.submit_event("first")
    assert entered.wait(1.)
    try:
        started = time.monotonic()
        for index in range(20):
            assert printer.submit_event(str(index))
        assert time.monotonic() - started < .5
        assert printer._events.qsize() == 16
        assert printer.dropped == 4
        release.set()
        assert finished.wait(1.)
        assert seen == ["first"] + [str(index) for index in range(4, 20)]
    finally:
        release.set()
        printer.close()


def test_close_drains_queued_events_when_terminal_is_responsive():
    seen = []
    printer = LatestStatusPrinter(seen.append)
    for event in ("released", "ready", "stopped"):
        assert printer.submit_event(event)
    printer.close(timeout=1.)
    assert seen == ["released", "ready", "stopped"]
    assert not printer._thread.is_alive()
    assert printer.submit_event("closed") is False
