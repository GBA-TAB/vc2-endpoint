// vc2_xdma: the hardware backend over the Xilinx xdma driver's character devices (see vc2_xdma.h).
// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include "vc2_xdma.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

// status block registers (byte offsets from VC2X_STATUS_BASE)
enum { R_ID = 0x00, R_VERSION = 0x04, R_FLAGS = 0x08, R_PICCOUNT = 0x0C, R_LINES = 0x10, R_PICS = 0x14, R_CTRL = 0x18 };

// the patched xdma driver's pre-map ioctls (host/xdma-premap, cdev_sgdma.h); a stock driver answers them with EINVAL
struct xdma_premap_ioctl { uint64_t addr, len; int32_t fd; uint32_t slot, segments, pad; };
struct xdma_premap_xfer { uint32_t slot, flags; uint64_t ep_addr; };
#define XDMA_PREMAP_SYNC_CPU   1u
#define IOCTL_XDMA_MAP_USER    _IOWR('q', 32, struct xdma_premap_ioctl)
#define IOCTL_XDMA_MAP_DMABUF  _IOWR('q', 33, struct xdma_premap_ioctl)
#define IOCTL_XDMA_UNMAP       _IO('q', 34)
#define IOCTL_XDMA_XFER_MAPPED _IOW('q', 35, struct xdma_premap_xfer)
#define IOCTL_XDMA_SYNC        _IOW('q', 36, struct xdma_premap_xfer)

#define MAX_RANGES 8
typedef struct {
    int used;
    uint8_t *buf;        // user memory (else NULL)
    int dfd;             // dma-buf (dup), else -1
    size_t off, len;     // the region: dma-buf offset, or 0 for user memory; its length
    int ds;              // the driver slot of the whole region, -1 on a stock driver (user memory: read())
    struct { size_t off, len; int ds; } r[MAX_RANGES];
    int nr;
} mslot;

typedef struct {
    int h2c, c2h, user;
    int premap;    // the driver has the pre-map ioctls: -1 not probed yet, 0 no, 1 yes
    mslot m[VC2X_MAX_SLOTS];
} hw;

// The patched driver answers IOCTL_XDMA_SYNC with a NULL argument with EFAULT (copy_from_user); a stock one doesn't
// know the ioctl (EINVAL).
static int has_premap(hw *h)
{
    if (h->premap < 0) {
        int e = errno;
        h->premap = ioctl(h->c2h, IOCTL_XDMA_SYNC, NULL) && errno == EFAULT;
        errno = e;
    }
    return h->premap;
}

static int rd32(int fd, uint32_t off, uint32_t *v)
{
    ssize_t n = pread(fd, v, 4, VC2X_STATUS_BASE + off);
    if (n == 4) return 0;
    if (n >= 0) errno = EIO;
    return -1;
}

static int wr32(int fd, uint32_t off, uint32_t v)
{
    ssize_t n = pwrite(fd, &v, 4, VC2X_STATUS_BASE + off);
    if (n == 4) return 0;
    if (n >= 0) errno = EIO;
    return -1;
}

// a whole transfer, starting at the window base every time (the window is a byte stream)
static int xfer(int fd, void *buf, size_t len, uint64_t base, int write)
{
    uint8_t *p = buf;
    while (len) {
        ssize_t n = write ? pwrite(fd, p, len, (off_t)base) : pread(fd, p, len, (off_t)base);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) { errno = EIO; return -1; }
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static int hw_status(vc2x *x, struct vc2x_status *s)
{
    hw *h = x->priv;
    if (rd32(h->user, R_ID, &s->id) || rd32(h->user, R_VERSION, &s->version) || rd32(h->user, R_FLAGS, &s->flags)
        || rd32(h->user, R_PICCOUNT, &s->picture_count) || rd32(h->user, R_LINES, &s->lines_done)
        || rd32(h->user, R_PICS, &s->pictures_done))
        return -1;
    return 0;
}

static int hw_check(vc2x *x)
{
    hw *h = x->priv;
    uint32_t id;
    if (rd32(h->user, R_ID, &id)) return -1;
    if (id != VC2X_ID) { errno = ENODEV; return -1; }
    return 0;
}

static int hw_reset(vc2x *x)
{
    hw *h = x->priv;
    if (hw_check(x) || wr32(h->user, R_CTRL, 1)) return -1;
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        uint32_t f;
        if (rd32(h->user, R_FLAGS, &f)) return -1;
        if ((f & VC2X_IDLE) && !(f & (VC2X_ERRORS | VC2X_C2H_DUMPED))) return 0;
        clock_gettime(CLOCK_MONOTONIC, &t);
        if ((t.tv_sec - t0.tv_sec) * 1000000000L + (t.tv_nsec - t0.tv_nsec) > 1000000000L) { errno = ETIMEDOUT; return -1; }
        usleep(1000);
    }
}

static int hw_send(vc2x *x, const void *buf, size_t len)
{
    if (len % 16) { errno = EINVAL; return -1; }
    return xfer(((hw *)x->priv)->h2c, (void *)buf, len, VC2X_H2C_BASE, 1);
}

static int hw_recv(vc2x *x, void *buf, size_t len)
{
    hw *h = x->priv;
    if (xfer(h->c2h, buf, len, VC2X_C2H_BASE, 0)) return -1;
    // fail-fast C2H (pmod-b3, rm_uhd3 and later): a read on a stopped decoder ends at once with zeros, which come
    // back as a normal transfer; only the sticky flag tells them apart. Older RMs read bit 6 as 0 (their reads wait
    // for the xdma driver's 10 s timeout instead: libxdma loses an SLVERR on a transfer's first descriptor).
    uint32_t f;
    if (rd32(h->user, R_FLAGS, &f)) return -1;
    if (f & VC2X_C2H_DUMPED) { errno = EIO; return -1; }
    return 0;
}

// one driver mapping of [off, off + len) of slot s: 0 and *ds, or -1/errno
static int drv_map(hw *h, mslot *s, size_t off, size_t len, int *ds)
{
    if (!has_premap(h)) { errno = ENOTSUP; return -1; }
    struct xdma_premap_ioctl m;
    memset(&m, 0, sizeof m);
    m.len = len;
    if (s->buf) {
        m.addr = (uint64_t)(uintptr_t)(s->buf + off);
        m.fd = -1;
    } else {
        m.addr = s->off + off;
        m.fd = s->dfd;
    }
    if (ioctl(h->c2h, s->buf ? IOCTL_XDMA_MAP_USER : IOCTL_XDMA_MAP_DMABUF, &m)) return -1;
    *ds = (int)m.slot;
    return 0;
}

static int new_slot(hw *h)
{
    for (int i = 0; i < VC2X_MAX_SLOTS; i++)
        if (!h->m[i].used) {
            memset(&h->m[i], 0, sizeof h->m[i]);
            h->m[i].used = 1;
            h->m[i].dfd = -1;
            h->m[i].ds = -1;
            return i;
        }
    errno = ENOSPC;
    return -1;
}

static void hw_unmap(vc2x *x, int slot)
{
    hw *h = x->priv;
    if (slot < 0 || slot >= VC2X_MAX_SLOTS || !h->m[slot].used) return;
    mslot *s = &h->m[slot];
    for (int i = 0; i < s->nr; i++) ioctl(h->c2h, IOCTL_XDMA_UNMAP, (unsigned long)s->r[i].ds);
    if (s->ds >= 0) ioctl(h->c2h, IOCTL_XDMA_UNMAP, (unsigned long)s->ds);
    if (s->dfd >= 0) close(s->dfd);
    memset(s, 0, sizeof *s);
}

static int hw_map(vc2x *x, void *buf, size_t len)
{
    hw *h = x->priv;
    if (!buf || !len) { errno = EINVAL; return -1; }
    int i = new_slot(h);
    if (i < 0) return -1;
    mslot *s = &h->m[i];
    s->buf = buf;
    s->len = len;
    if (drv_map(h, s, 0, len, &s->ds)) {
        if (errno != ENOTSUP) { int e = errno; hw_unmap(x, i); errno = e; return -1; }
        s->ds = -1;    // stock driver: vc2x_recv_slot uses read() into the buffer
    }
    return i;
}

static int hw_map_dmabuf(vc2x *x, int dmabuf_fd, size_t off, size_t len)
{
    hw *h = x->priv;
    if (dmabuf_fd < 0 || !len) { errno = EINVAL; return -1; }
    int i = new_slot(h);
    if (i < 0) return -1;
    mslot *s = &h->m[i];
    s->dfd = dup(dmabuf_fd);
    s->off = off;
    s->len = len;
    if (s->dfd < 0 || drv_map(h, s, 0, len, &s->ds)) { int e = errno; hw_unmap(x, i); errno = e; return -1; }
    return i;
}

static int hw_recv_slot(vc2x *x, int slot, size_t off, size_t len)
{
    hw *h = x->priv;
    if (slot < 0 || slot >= VC2X_MAX_SLOTS || !h->m[slot].used) { errno = EBADF; return -1; }
    mslot *s = &h->m[slot];
    if (!len) { off = 0; len = s->len; }
    if (off > s->len || len > s->len - off) { errno = EINVAL; return -1; }
    if (s->ds < 0) {    // user memory on a stock driver
        if (xfer(h->c2h, s->buf + off, len, VC2X_C2H_BASE, 0)) return -1;
    } else {
        int ds = s->ds;
        if (off || len != s->len) {    // a range: its own driver mapping, made once
            int k;
            for (k = 0; k < s->nr; k++)
                if (s->r[k].off == off && s->r[k].len == len) break;
            if (k == s->nr) {
                if (s->nr == MAX_RANGES) { errno = ENOSPC; return -1; }
                if (drv_map(h, s, off, len, &s->r[k].ds)) return -1;
                s->r[k].off = off;
                s->r[k].len = len;
                s->nr++;
            }
            ds = s->r[k].ds;
        }
        struct xdma_premap_xfer t = { (uint32_t)ds, 0, VC2X_C2H_BASE };
        for (;;) {
            if (!ioctl(h->c2h, IOCTL_XDMA_XFER_MAPPED, &t)) break;
            if (errno != EINTR) return -1;
        }
    }
    uint32_t f;
    if (rd32(h->user, R_FLAGS, &f)) return -1;
    if (f & VC2X_C2H_DUMPED) { errno = EIO; return -1; }
    return 0;
}

static int hw_sync_cpu(vc2x *x, int slot)
{
    hw *h = x->priv;
    if (slot < 0 || slot >= VC2X_MAX_SLOTS || !h->m[slot].used) { errno = EBADF; return -1; }
    mslot *s = &h->m[slot];
    if (s->dfd >= 0) {    // the exporter does the cache work
        struct dma_buf_sync b = { DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ };
        if (ioctl(s->dfd, DMA_BUF_IOCTL_SYNC, &b)) return -1;
        b.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
        return ioctl(s->dfd, DMA_BUF_IOCTL_SYNC, &b) ? -1 : 0;
    }
    if (s->ds < 0) return 0;    // read() already did it
    struct xdma_premap_xfer t = { (uint32_t)s->ds, XDMA_PREMAP_SYNC_CPU, 0 };
    return ioctl(h->c2h, IOCTL_XDMA_SYNC, &t) ? -1 : 0;
}

static void hw_close(vc2x *x)
{
    hw *h = x->priv;
    for (int i = 0; i < VC2X_MAX_SLOTS; i++) hw_unmap(x, i);
    if (h->h2c >= 0) close(h->h2c);
    if (h->c2h >= 0) close(h->c2h);
    if (h->user >= 0) close(h->user);
    free(h);
    free(x);
}

static const struct vc2x_ops hw_ops = { hw_check, hw_reset, hw_send, hw_recv, hw_status, hw_close,
                                        hw_map, hw_map_dmabuf, hw_recv_slot, hw_sync_cpu, hw_unmap };

// Without a model backend: NULL / ENOSYS. Builds that link the model (vc2-endpoint: lib/vc2_xdma_model.c) define
// VC2X_HAVE_MODEL, because in a static library a weak default would win over an archive member that defines it.
#ifndef VC2X_HAVE_MODEL
__attribute__((weak)) vc2x *vc2x_model_open(const char *arg)
{
    (void)arg;
    errno = ENOSYS;
    return NULL;
}
#endif

vc2x *vc2x_open(const char *dev)
{
    if (!strncmp(dev, "model:", 6)) return vc2x_model_open(dev + 6);
    vc2x *x = calloc(1, sizeof *x);
    hw *h = calloc(1, sizeof *h);
    if (!x || !h) { free(x); free(h); errno = ENOMEM; return NULL; }
    h->h2c = h->c2h = h->user = -1;
    h->premap = -1;
    x->ops = &hw_ops;
    x->priv = h;
    char path[256];
    snprintf(path, sizeof path, "%s_h2c_0", dev);
    h->h2c = open(path, O_WRONLY);
    snprintf(path, sizeof path, "%s_c2h_0", dev);
    h->c2h = open(path, O_RDONLY);
    snprintf(path, sizeof path, "%s_user", dev);
    h->user = open(path, O_RDWR);
    if (h->h2c < 0 || h->c2h < 0 || h->user < 0) {
        int e = errno;
        hw_close(x);
        errno = e;
        return NULL;
    }
    return x;
}

void vc2x_close(vc2x *x) { if (x) x->ops->close(x); }
int vc2x_check(vc2x *x) { return x->ops->check(x); }
int vc2x_reset(vc2x *x) { return x->ops->reset(x); }
int vc2x_send(vc2x *x, const void *buf, size_t len) { return x->ops->send(x, buf, len); }
int vc2x_recv(vc2x *x, void *buf, size_t len) { return x->ops->recv(x, buf, len); }
int vc2x_status(vc2x *x, struct vc2x_status *s) { return x->ops->status(x, s); }

int vc2x_map(vc2x *x, void *buf, size_t len)
{
    if (!x->ops->map) { errno = ENOSYS; return -1; }
    return x->ops->map(x, buf, len);
}
int vc2x_map_dmabuf(vc2x *x, int dmabuf_fd, size_t off, size_t len)
{
    if (!x->ops->map_dmabuf) { errno = ENOSYS; return -1; }
    return x->ops->map_dmabuf(x, dmabuf_fd, off, len);
}
int vc2x_recv_slot(vc2x *x, int slot)
{
    if (!x->ops->recv_slot) { errno = ENOSYS; return -1; }
    return x->ops->recv_slot(x, slot, 0, 0);
}
int vc2x_recv_slot_range(vc2x *x, int slot, size_t off, size_t len)
{
    if (!x->ops->recv_slot) { errno = ENOSYS; return -1; }
    if (!len) { errno = EINVAL; return -1; }
    return x->ops->recv_slot(x, slot, off, len);
}
int vc2x_sync_cpu(vc2x *x, int slot)
{
    if (!x->ops->sync_cpu) { errno = ENOSYS; return -1; }
    return x->ops->sync_cpu(x, slot);
}
void vc2x_unmap(vc2x *x, int slot) { if (x->ops->unmap) x->ops->unmap(x, slot); }
