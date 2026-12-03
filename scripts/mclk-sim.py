#!/usr/bin/env python3
"""A media clock record for tests (layout: MXL fork mxl/mediaclock.h): media time = CLOCK_REALTIME + 37 s at start,
then CLOCK_MONOTONIC_RAW scaled by --ppm, rewritten every 100 ms. Lets vc2send/vc2recv --media-clock be tested on
one host; a deliberate --ppm shows that pacing and stamps follow the record, not the system clock. Not for the plant."""
import argparse, mmap, os, struct, time
ap = argparse.ArgumentParser(); ap.add_argument("record"); ap.add_argument("--ppm", type=float, default=100.0)
ap.add_argument("--seconds", type=float, default=0, help="stop after (0: run on)")
a = ap.parse_args()
raw = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
r0, m0, rate = raw(), time.time_ns() + 37_000_000_000, 1 + a.ppm * 1e-6
fd = os.open(a.record + ".new", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644); os.ftruncate(fd, 4096)
m = mmap.mmap(fd, 4096); struct.pack_into("<IIII", m, 0, 0x434D584D, 1, 0, 1); seq = 0; first = True
t_end = time.monotonic() + a.seconds if a.seconds else None
while t_end is None or time.monotonic() < t_end:
    now = raw(); media = m0 + int((now - r0) * rate)
    seq += 1; struct.pack_into("<I", m, 8, seq)
    struct.pack_into("<Iqqdq", m, 12, 1, now, media, rate, now)
    seq += 1; struct.pack_into("<I", m, 8, seq)
    if first: os.rename(a.record + ".new", a.record); first = False
    time.sleep(0.1)
