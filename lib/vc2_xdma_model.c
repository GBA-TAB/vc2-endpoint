// vc2_xdma_model: the software stand-in for the VC-2 decoder card behind the vc2_xdma API (vc2x_open("model:...")).
// SPDX-License-Identifier: MIT
//
// It takes the H2C stream of format v0 (docs/FPGA.md section 9), rebuilds each access unit with the card model
// (vc2_fpga_model_au), decodes it with the CPU decoder straight into interleaved NV20 (Y line, CbCr line, ...), and
// hands the bytes out through vc2x_recv, as the card's C2H window does. It behaves like the card where that is
// visible to the host:
//   - back-pressure: vc2x_send blocks while QUEUE pictures wait to be read, vc2x_recv blocks until bytes exist;
//   - the status block: picture count and luma lines of the picture being output, pictures completed, the flags;
//   - VC2X_ERR_MAGIC (no descriptor where one must start), VC2X_ERR_FORMAT (a picture outside the subset) and
//     VC2X_ERR_OVERRUN (the slices run past the descriptor's slice bytes): the card stops at that descriptor and
//     puts nothing out for it; the pictures before it come out complete. Until vc2x_reset the H2C writes complete
//     and their data is discarded, and a C2H read that finds nothing left fails at once with EIO (SLVERR on the
//     card; pmod-b3, 2026-11-22T0125Z). The model does the same.
//   - VC2X_ERR_GEOM: more than 8 level-4 rows per slice row (the card's band buffers). The card puts out a
//     full-length picture with undefined content, the model a correct one; the flag stays until reset.
//   VC2X_SATURATED is never set: the CPU decoder computes at full width.
// Arguments after "model:", comma separated: threads=N (decoder threads, default 2), cpus=a/b/c (pin them),
// queue=N (pictures held before vc2x_send blocks, default 2).
#define _GNU_SOURCE
#define VC2X_HAVE_MODEL
#include "vc2_xdma.h"
#include "vc2_fpga.h"
#include "vc2_priv.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct pic { struct pic *next; uint8_t *data; size_t len, pos, pair; uint32_t count; } pic;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    vc2_dec *dec;
    uint8_t *in, *au;      // H2C bytes not yet used; the rebuilt access unit
    size_t in_len, in_cap, au_cap;
    pic *head, *tail;
    int queued, queue, lost;
    uint32_t flags, pictures_done, last_count, gen;
    // pre-mapped receive buffers (vc2x_map / vc2x_map_dmabuf): the model only remembers where they are;
    // a dma-buf is mmap()ed here (the card's driver would map it for DMA instead)
    struct { uint8_t *p; size_t len; void *mapped; size_t mapped_len; int fd; } slot[VC2X_MAX_SLOTS];
} model;

static int geom_ok(const vc2_fpga_desc *d)
{
    int ph = (d->height + 15) & ~15; // padded to 2^depth
    return (ph / 2) / d->slices_y <= 8; // level-4 band rows per slice row
}

static const char *subset(const vc2_fpga_desc *d)
{
    vc2_seq s = { .major = 2, .width = d->width, .height = d->height, .chroma = d->chroma, .bit_depth = d->bit_depth };
    vc2_pic p = { .wavelet = d->wavelet, .depth = d->depth, .slices_x = d->slices_x, .slices_y = d->slices_y,
                  .prefix_bytes = d->prefix_bytes, .size_scaler = d->size_scaler };
    if (d->slices_x < 1 || d->slices_y < 1 || d->depth < 1 || d->depth > 5) return "bad geometry";
    if (d->out_width && d->width == 2048 && d->height == 2160 && d->slices_x == VC2_FPGA_HALF_SLICES) {
        s.width = 3840; p.slices_x = 30; // a 2160p half unit: the subset is the full picture's
    }
    return vc2_fpga_subset(&s, &p);
}

// one access unit from the head of m->in, called with the lock held; returns the bytes used, 0 = need more
static size_t one(model *m, uint32_t gen)
{
    vc2_fpga_desc d;
    if (m->in_len < VC2_FPGA_DESC_LEN) return 0;
    if (vc2_fpga_desc_read(m->in, m->in_len, &d)) { m->lost = 1; m->flags |= VC2X_ERR_MAGIC; return m->in_len; }
    size_t total = (VC2_FPGA_DESC_LEN + (size_t)d.slice_bytes + VC2_FPGA_ALIGN - 1) & ~(size_t)(VC2_FPGA_ALIGN - 1);
    if (m->in_len < total) return 0;
    if (subset(&d)) { m->lost = 1; m->flags |= VC2X_ERR_FORMAT; return m->in_len; }
    if (!geom_ok(&d)) m->flags |= VC2X_ERR_GEOM;
    if (m->au_cap < d.slice_bytes + 256) {
        free(m->au);
        m->au_cap = d.slice_bytes + 256;
        if (!(m->au = calloc(1, m->au_cap + VC2_INPUT_PADDING))) { m->au_cap = 0; return 0; }
    }
    size_t n = vc2_fpga_model_au(m->in, total, m->au, m->au_cap);
    // a crop (descriptor v1 / 2160p halves): the card outputs only columns crop_x0 .. crop_x0 + out_width - 1
    int crop = d.out_width > 0 && d.out_width < d.width;
    int ow = crop ? d.out_width : d.width;
    size_t line = vc2x_line_bytes(d.width), oline = vc2x_line_bytes(ow), size = vc2x_picture_bytes(ow, d.height);
    pic *p = calloc(1, sizeof *p);
    uint8_t *full = 0;
    if (p) p->data = malloc(size);
    if (p && crop) full = malloc(vc2x_picture_bytes(d.width, d.height));
    if (!n || !p || !p->data || (crop && !full)) { if (p) free(p->data); free(p); free(full); m->lost = 1; m->flags |= VC2X_ERR_OVERRUN; return m->in_len; }
    // decode without the lock, so that vc2x_recv and vc2x_status go on meanwhile
    pthread_mutex_unlock(&m->mu);
    uint8_t *dst = crop ? full : p->data;
    vc2_dec_set_nv20(m->dec, dst, dst + line, 2 * line);
    vc2_frame f;
    int bad = vc2_dec_decode(m->dec, m->au, n, &f);
    if (!bad && crop) { // crop_x0 and out_width are multiples of 64 samples: whole bytes in both planes
        size_t x0 = vc2x_line_bytes(d.crop_x0);
        for (int r = 0; r < 2 * d.height; r++) memcpy(p->data + (size_t)r * oline, full + (size_t)r * line + x0, oline);
    }
    free(full);
    pthread_mutex_lock(&m->mu);
    if (bad || gen != m->gen) { // decoder error, or a reset meanwhile
        free(p->data); free(p);
        if (gen != m->gen) return 0;
        m->lost = 1; m->flags |= VC2X_ERR_OVERRUN;
        return m->in_len;
    }
    p->len = size; p->pair = 2 * oline; p->count = d.au_index;
    if (m->tail) m->tail->next = p; else m->head = p;
    m->tail = p;
    m->queued++;
    pthread_cond_broadcast(&m->cv);
    return total;
}

static int m_send(vc2x *x, const void *buf, size_t len)
{
    model *m = x->priv;
    if (len % 16) { errno = EINVAL; return -1; }
    pthread_mutex_lock(&m->mu);
    uint32_t gen = m->gen;
    if (m->lost) { pthread_mutex_unlock(&m->mu); return 0; } // the card discards H2C data until a reset
    if (m->in_len + len > m->in_cap) {
        size_t cap = (m->in_len + len) * 2;
        uint8_t *n = realloc(m->in, cap);
        if (!n) { pthread_mutex_unlock(&m->mu); errno = ENOMEM; return -1; }
        m->in = n; m->in_cap = cap;
    }
    memcpy(m->in + m->in_len, buf, len);
    m->in_len += len;
    for (;;) {
        while (m->queued >= m->queue && gen == m->gen) pthread_cond_wait(&m->cv, &m->mu); // back-pressure
        if (gen != m->gen) break;
        size_t used = one(m, gen);
        if (!used || gen != m->gen) break;
        memmove(m->in, m->in + used, m->in_len - used);
        m->in_len -= used;
        if (m->lost) { m->in_len = 0; break; }
    }
    if (m->lost) pthread_cond_broadcast(&m->cv); // a waiting recv with nothing left fails now
    pthread_mutex_unlock(&m->mu);
    return 0;
}

static int m_recv(vc2x *x, void *buf, size_t len)
{
    model *m = x->priv;
    uint8_t *o = buf;
    pthread_mutex_lock(&m->mu);
    uint32_t gen = m->gen;
    while (len) {
        while (!m->head && !m->lost && gen == m->gen) pthread_cond_wait(&m->cv, &m->mu);
        if (gen != m->gen) { pthread_mutex_unlock(&m->mu); errno = ECANCELED; return -1; }
        if (!m->head) { m->flags |= VC2X_C2H_DUMPED; pthread_mutex_unlock(&m->mu); errno = EIO; return -1; } // stopped, nothing left (rm_uhd3: dumped read + EIO)
        pic *p = m->head;
        if (len % p->pair) { pthread_mutex_unlock(&m->mu); errno = EINVAL; return -1; }
        size_t n = p->len - p->pos < len ? p->len - p->pos : len;
        memcpy(o, p->data + p->pos, n);
        o += n; len -= n; p->pos += n;
        m->last_count = p->count;
        if (p->pos == p->len) {
            m->head = p->next;
            if (!m->head) m->tail = 0;
            m->queued--; m->pictures_done++;
            free(p->data); free(p);
            pthread_cond_broadcast(&m->cv);
        }
    }
    pthread_mutex_unlock(&m->mu);
    return 0;
}

static int m_status(vc2x *x, struct vc2x_status *s)
{
    model *m = x->priv;
    pthread_mutex_lock(&m->mu);
    memset(s, 0, sizeof *s);
    s->id = VC2X_ID;
    s->version = 0x10000; // the model, version 1.0
    s->flags = m->flags | (!m->head && !m->in_len ? VC2X_IDLE : 0);
    s->picture_count = m->head ? m->head->count : m->last_count;
    s->lines_done = m->head ? (uint32_t)(m->head->pos / m->head->pair) : 0;
    s->pictures_done = m->pictures_done;
    pthread_mutex_unlock(&m->mu);
    return 0;
}

static int m_check(vc2x *x) { (void)x; return 0; }

static int m_reset(vc2x *x)
{
    model *m = x->priv;
    pthread_mutex_lock(&m->mu);
    m->gen++; // blocked send / recv calls return
    while (m->head) { pic *p = m->head; m->head = p->next; free(p->data); free(p); }
    m->tail = 0; m->queued = 0; m->in_len = 0; m->lost = 0; m->flags = 0;
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
    return 0;
}

static int slot_new(model *m)
{
    for (int i = 0; i < VC2X_MAX_SLOTS; i++) if (!m->slot[i].p) return i;
    errno = ENOSPC; return -1;
}
static int m_map(vc2x *x, void *buf, size_t len)
{
    model *m = x->priv;
    if (!buf || !len) { errno = EINVAL; return -1; }
    int i = slot_new(m); if (i < 0) return -1;
    m->slot[i].p = buf; m->slot[i].len = len; m->slot[i].mapped = 0; m->slot[i].fd = -1;
    return i;
}
static int m_map_dmabuf(vc2x *x, int fd, size_t off, size_t len)
{
    model *m = x->priv;
    if (fd < 0 || !len) { errno = EINVAL; return -1; }
    int i = slot_new(m); if (i < 0) return -1;
    off_t end = lseek(fd, 0, SEEK_END);                  // a dma-buf reports its size this way
    if (end > 0 && off + len > (size_t)end) { errno = EINVAL; return -1; }
    int d = dup(fd); if (d < 0) return -1;
    void *p = mmap(0, off + len, PROT_READ | PROT_WRITE, MAP_SHARED, d, 0);
    if (p == MAP_FAILED) { int e = errno; close(d); errno = e; return -1; }
    m->slot[i].mapped = p; m->slot[i].mapped_len = off + len; m->slot[i].fd = d;
    m->slot[i].p = (uint8_t *)p + off; m->slot[i].len = len;
    return i;
}
static int m_recv_slot(vc2x *x, int i, size_t off, size_t len)
{
    model *m = x->priv;
    if (i < 0 || i >= VC2X_MAX_SLOTS || !m->slot[i].p) { errno = EBADF; return -1; }
    if (!len) { off = 0; len = m->slot[i].len; }
    if (off > m->slot[i].len || len > m->slot[i].len - off) { errno = EINVAL; return -1; }
    return m_recv(x, m->slot[i].p + off, len);
}
static int m_sync_cpu(vc2x *x, int i)
{
    model *m = x->priv;
    if (i < 0 || i >= VC2X_MAX_SLOTS || !m->slot[i].p) { errno = EBADF; return -1; }
    return 0;                                            // the model wrote with the CPU
}
static void m_unmap(vc2x *x, int i)
{
    model *m = x->priv;
    if (i < 0 || i >= VC2X_MAX_SLOTS || !m->slot[i].p) return;
    if (m->slot[i].mapped) { munmap(m->slot[i].mapped, m->slot[i].mapped_len); close(m->slot[i].fd); }
    memset(&m->slot[i], 0, sizeof m->slot[i]);
}

static void m_close(vc2x *x)
{
    model *m = x->priv;
    for (int i = 0; i < VC2X_MAX_SLOTS; i++) m_unmap(x, i);
    m_reset(x);
    vc2_dec_free(m->dec);
    free(m->in); free(m->au);
    pthread_mutex_destroy(&m->mu); pthread_cond_destroy(&m->cv);
    free(m); free(x);
}

static const struct vc2x_ops model_ops = { m_check, m_reset, m_send, m_recv, m_status, m_close,
                                            m_map, m_map_dmabuf, m_recv_slot, m_sync_cpu, m_unmap };

vc2x *vc2x_model_open(const char *arg)
{
    int threads = 2, queue = 2, cpus[64], ncpu = 0;
    for (const char *a = arg; a && *a;) {
        if (!strncmp(a, "threads=", 8)) threads = atoi(a + 8);
        else if (!strncmp(a, "queue=", 6)) queue = atoi(a + 6);
        else if (!strncmp(a, "cpus=", 5)) {
            for (const char *c = a + 5; *c && *c != ',' && ncpu < 64;) {
                cpus[ncpu++] = atoi(c);
                while (*c && *c != '/' && *c != ',') c++;
                if (*c == '/') c++;
            }
        } else { errno = EINVAL; return NULL; }
        a = strchr(a, ',');
        if (a) a++;
    }
    if (threads < 1 || threads > 64 || queue < 1 || (ncpu && ncpu < threads)) { errno = EINVAL; return NULL; }
    vc2x *x = calloc(1, sizeof *x);
    model *m = calloc(1, sizeof *m);
    if (!x || !m || !(m->dec = vc2_dec_new(threads, ncpu ? cpus : 0))) { free(x); free(m); errno = ENOMEM; return NULL; }
    pthread_mutex_init(&m->mu, 0);
    pthread_cond_init(&m->cv, 0);
    m->queue = queue;
    x->ops = &model_ops;
    x->priv = m;
    return x;
}
