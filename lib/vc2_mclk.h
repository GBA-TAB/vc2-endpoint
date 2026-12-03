// The media clock record (MXL's mxl/mediaclock.h, our fork): PTP (TAI) time decoupled from the system clock.
// A publisher (ptp-clock-manager on a PHC, or a stream-locked clock on a receive-only host) rewrites it a few
// times a second; readers extrapolate from CLOCK_MONOTONIC_RAW. vc2send/vc2recv take RTP time from it, so a
// thin host without its own PTP stack still stamps and measures on the plant's time.
#pragma once
#include <stdint.h>

typedef struct vc2_mclk vc2_mclk;

// NULL on error (message on stderr): missing file, wrong magic or version.
vc2_mclk *vc2_mclk_open(const char *path);
void vc2_mclk_close(vc2_mclk *m);
// Media (TAI) time now, ns. Keeps extrapolating when the publisher stops (holdover); never falls back
// to the system clock (that would jump by the difference between the two timescales).
int64_t vc2_mclk_now_ns(vc2_mclk *m);
// CLOCK_MONOTONIC_RAW ns at which the media clock reads media_ns (for sleeping until a media time).
int64_t vc2_mclk_raw_at(vc2_mclk *m, int64_t media_ns);
// Seconds since the publisher's last update; flags (bit 0: locked to a grandmaster).
double vc2_mclk_age_s(vc2_mclk *m);
uint32_t vc2_mclk_flags(vc2_mclk *m);
// Sleep until the media clock reads media_ns (CLOCK_MONOTONIC relative sleeps, re-aimed on wake).
void vc2_mclk_sleep_until(vc2_mclk *m, int64_t media_ns);
