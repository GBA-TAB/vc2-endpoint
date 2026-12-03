// Reader of MXL's media clock record (layout: mxl/mediaclock.h in the GBA-TAB/mxl fork). See vc2_mclk.h.
#define _GNU_SOURCE
#include "vc2_mclk.h"
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define MAGIC 0x434D584DU // "MXMC" little-endian
#define VERSION 1U

typedef struct {
    uint32_t magic, version;
    _Atomic uint32_t seq; // seqlock: odd while the publisher writes
    uint32_t flags;
    int64_t ref_raw, ref_media;
    double rate;
    int64_t updated_raw;
    uint8_t gm[8], reserved[16];
} rec_t;

struct vc2_mclk { const volatile rec_t *r; };

static int64_t raw_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec; }

vc2_mclk *vc2_mclk_open(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return NULL; }
    void *p = mmap(NULL, 4096, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { perror("mmap"); return NULL; }
    const rec_t *r = p;
    if (r->magic != MAGIC || r->version != VERSION) { fprintf(stderr, "%s: not a version %u media clock record\n", path, VERSION); munmap(p, 4096); return NULL; }
    vc2_mclk *m = calloc(1, sizeof *m);
    m->r = r;
    return m;
}

void vc2_mclk_close(vc2_mclk *m) { if (m) { munmap((void *)m->r, 4096); free(m); } }

// one consistent copy of the record (seqlock)
static rec_t snap(vc2_mclk *m)
{
    rec_t c;
    for (;;) {
        uint32_t s1 = atomic_load_explicit(&((rec_t *)m->r)->seq, memory_order_acquire);
        if (s1 & 1) continue;
        memcpy(&c, (const void *)m->r, sizeof c);
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&((rec_t *)m->r)->seq, memory_order_relaxed) == s1) return c;
    }
}

int64_t vc2_mclk_now_ns(vc2_mclk *m)
{
    rec_t c = snap(m);
    return c.ref_media + (int64_t)((double)(raw_now() - c.ref_raw) * c.rate);
}

int64_t vc2_mclk_raw_at(vc2_mclk *m, int64_t media_ns)
{
    rec_t c = snap(m);
    return c.ref_raw + (int64_t)((double)(media_ns - c.ref_media) / c.rate);
}

double vc2_mclk_age_s(vc2_mclk *m) { rec_t c = snap(m); return (double)(raw_now() - c.updated_raw) * 1e-9; }
uint32_t vc2_mclk_flags(vc2_mclk *m) { return snap(m).flags; }

void vc2_mclk_sleep_until(vc2_mclk *m, int64_t media_ns)
{
    // CLOCK_MONOTONIC and MONOTONIC_RAW differ only by NTP's slew (ppm): a relative sleep of d raw ns is off by
    // at most d * slew; re-aim once on wake for long sleeps.
    for (int i = 0; i < 2; i++) {
        int64_t d = vc2_mclk_raw_at(m, media_ns) - raw_now();
        if (d <= 0) return;
        struct timespec t = { .tv_sec = d / 1000000000, .tv_nsec = d % 1000000000 };
        clock_nanosleep(CLOCK_MONOTONIC, 0, &t, NULL);
    }
}
