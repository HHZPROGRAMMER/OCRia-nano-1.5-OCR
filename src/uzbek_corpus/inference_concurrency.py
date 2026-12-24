"""Host-wide request limits for guarded corpus inference."""

import errno
import fcntl
import os
import random
import time


TOTAL_SLOTS = 48
CORRECTION_ONLY = os.environ.get("UZBEK_CORPUS_INFERENCE_ALLOCATION") == "correction-only"
CORRECTION_SLOTS = TOTAL_SLOTS if CORRECTION_ONLY else 32
RECOVERY_SLOTS = TOTAL_SLOTS - CORRECTION_SLOTS


def _slot_directory():
    from uzbek_corpus.config import ROOT

    return ROOT / "checkpoints" / "inference_slots"


def reserve_inference_slot(*, correction=False):
    """Return a locked handle. Closing it (or exiting the process) returns capacity."""
    first, count = (0, CORRECTION_SLOTS) if correction else (CORRECTION_SLOTS, RECOVERY_SLOTS)
    if count == 0:
        raise OSError(errno.EBUSY, "No inference slots allocated to recovery")
    directory = _slot_directory()
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        offset = random.randrange(count)
        for index in range(count):
            slot = directory / f"{first + (offset + index) % count:02d}.lock"
            handle = slot.open("ab")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
            except BaseException:
                handle.close()
                raise
            else:
                return handle
        time.sleep(random.uniform(0.1, 0.2))


def inference_snapshot(*, correction_pid=None, correction_limit=CORRECTION_SLOTS):
    """Count held request slots across processes without taking a writer lock."""
    directory = _slot_directory()
    # The dashboard can have a different allocation environment from the worker.
    # Identify actual HTTP leases by owner, without competing for the locks.
    slots = {}
    for index in range(TOTAL_SLOTS):
        try:
            st = (directory / f"{index:02d}.lock").stat()
        except FileNotFoundError:
            continue
        slots[os.major(st.st_dev), os.minor(st.st_dev), st.st_ino] = index
    active = {"correction": 0, "recovery": 0}
    with open("/proc/locks") as locks:
        for line in locks:
            fields = line.split()
            if fields[1:4] != ["FLOCK", "ADVISORY", "WRITE"]:
                continue
            major, minor, inode = fields[5].split(":")
            index = slots.get((int(major, 16), int(minor, 16), int(inode)))
            if index is None:
                continue
            owned = int(fields[4]) == correction_pid if correction_pid else index < correction_limit
            active["correction" if owned else "recovery"] += 1
    return {
        **active,
        "combined": active["correction"] + active["recovery"],
        "correction_limit": correction_limit,
        "recovery_limit": TOTAL_SLOTS - correction_limit,
        "limit": TOTAL_SLOTS,
    }
