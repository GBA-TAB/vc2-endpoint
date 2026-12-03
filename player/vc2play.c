// vc2play: decodes a VC-2 HQ stream (4:2:2 10-bit) and shows it on a DRM plane as NV20. The decoder writes
// the packed NV20 lines straight into the scanout buffers (no repack pass); the display controller scales
// to the screen. Needs DRM master (desktop stopped).
//
//   vc2play [--frames N] [--threads N] [--cpus a,b,..] [--conn id --crtc id] [--plane id] [--gpu cl|vk] [--gpu-cpus a,b,..] file.vc2
//   vc2play --fpga DEV [--recv-cpu C] [--send-cpu C] [--reads N] [--v0|--v1] [--bounce] [--no-premap] [--frames N] [--conn/--crtc/--plane] file.vc2
// Pre-map (default): each scanout buffer is exported as a dma-buf and mapped for DMA once (vc2x_map_dmabuf, pmod-b3's
// patched xdma driver), each read is then one ioctl (2160p 54.8 instead of 50.1 pictures/s); a stock driver answers
// ENOTSUP and vc2play falls back to the bounce buffer; --no-premap: read() as before.
// --fpga: the decoder card (/dev/xdma0) or its model (model:...) decodes; vc2play packs the stream (2160p as two column
// halves, each 1920 wide) and reads the card's interleaved NV20 output (C2H) straight into the scanout buffers: one
// read per half picture (--reads N: N reads per half), one C2H read at a time (the C2H window is one ordered byte
// stream), NBUF buffers rotating so the read of picture N+1 overlaps the display of picture N. A 2160p picture is
// shown as two planes side by side (left half on the primary plane, right half on a free NV20 plane), flipped
// together by one atomic commit. --bounce: read into a page-aligned buffer and copy (if the driver can't pin the
// scanout buffers). CPU frequency policies are not set here: play.sh does it (VC2_GOVERNOR, needs root).
// --gpu: the last wavelet level on the GPU, which writes the NV20 lines into the scanout buffers itself (they are
// handed to it as dma-bufs); --gpu-cpus: cores for the GPU driver's threads.
// Defaults 224 / 93 = the Firefly's HDMI-A-2; plane 0 = the CRTC's own primary plane, found after the modeset.
// Mode: the picture's size at 50 Hz if the screen has it (then paced by vblank), else its preferred mode
// (paced by a timer). VC2_MODE=WxH@Hz picks another.
#define _GNU_SOURCE
#include "../lib/vc2.h"
#include "../lib/vc2_fpga.h"
#include "../lib/vc2_xdma.h"
#include <pthread.h>
#include <drm_fourcc.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#ifndef DRM_FORMAT_NV20
#define DRM_FORMAT_NV20 fourcc_code('N', 'V', '2', '0')
#endif
#define FPS 50
#define NBUF 3

struct buf { uint32_t handle, pitch, fb; uint8_t *map; uint64_t size; int dmabuf, slot; }; // slot: vc2x pre-map slot, or -1
struct fbuf { struct buf part[2]; };
static volatile int stop;
static void on_sig(int s) { (void)s; stop = 1; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double cpu(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int dumb(int fd, uint32_t w, uint32_t h, uint32_t bpp, struct buf *b)
{
    struct drm_mode_create_dumb c = { .width = w, .height = h, .bpp = bpp };
    if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &c)) return -1;
    struct drm_mode_map_dumb m = { .handle = c.handle };
    if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &m)) return -1;
    b->map = mmap(0, c.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, m.offset);
    if (b->map == MAP_FAILED) return -1;
    b->handle = c.handle; b->pitch = c.pitch; b->size = c.size;
    memset(b->map, 0, c.size);
    return 0;
}

static void pin(int c)
{
    if (c < 0) return;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s);
    if (pthread_setaffinity_np(pthread_self(), sizeof s, &s)) fprintf(stderr, "pin to cpu %d failed\n", c);
}
static uint32_t prop_id(int fd, uint32_t obj, uint32_t type, const char *name)
{
    drmModeObjectProperties *p = drmModeObjectGetProperties(fd, obj, type);
    uint32_t id = 0;
    for (uint32_t i = 0; p && i < p->count_props && !id; i++) {
        drmModePropertyRes *r = drmModeGetProperty(fd, p->props[i]);
        if (r && !strcmp(r->name, name)) id = r->prop_id;
        drmModeFreeProperty(r);
    }
    drmModeFreeObjectProperties(p);
    return id;
}

// --- the card path ---
typedef struct { uint8_t *h2c; size_t len; } unit;
typedef struct {
    vc2x *x;
    unit *u; int nu, frames, send_cpu, recv_cpu, parts, reads, err_send, err_recv;
    struct fbuf *b; size_t part_bytes; uint8_t *bounce;
    int premap;                  // receive through the buffers' vc2x slots (mapped once) instead of vc2x_recv
    pthread_mutex_t mu; pthread_cond_t cv;
    int filled, onscreen, recv_done;
    double recv_sum, recv_max;
} card;

static void *card_send(void *arg)
{
    card *c = arg;
    pin(c->send_cpu);
    for (int i = 0; i < c->frames && !stop; i++)
        if (vc2x_send(c->x, c->u[i % c->nu].h2c, c->u[i % c->nu].len)) { c->err_send = errno; break; }
    return 0;
}

static void *card_recv(void *arg)
{
    card *c = arg;
    pin(c->recv_cpu);
    size_t piece = c->part_bytes / c->reads;
    for (int j = 0; j < c->frames && !stop; j++) {
        pthread_mutex_lock(&c->mu); // buffer j % NBUF last held picture j - NBUF: free once a later one is on screen
        while (!(j < NBUF || c->onscreen > j - NBUF) && !stop) pthread_cond_wait(&c->cv, &c->mu);
        pthread_mutex_unlock(&c->mu);
        if (stop) break;
        double t0 = now();
        for (int k = 0; k < c->parts && !c->err_recv; k++) {
            uint8_t *dst = c->b[j % NBUF].part[k].map;
            int slot = c->premap && !c->bounce ? c->b[j % NBUF].part[k].slot : -1;
            for (int r = 0; r < c->reads; r++) {
                int e = slot >= 0 ? (c->reads == 1 ? vc2x_recv_slot(c->x, slot) : vc2x_recv_slot_range(c->x, slot, r * piece, piece))
                                  : vc2x_recv(c->x, (c->bounce ? c->bounce : dst) + r * piece, piece);
                if (e) { c->err_recv = errno; break; }
            }
            if (c->bounce && !c->err_recv) memcpy(dst, c->bounce, c->part_bytes);
        }
        if (c->err_recv) break;
        double dt = now() - t0;
        c->recv_sum += dt; if (dt > c->recv_max) c->recv_max = dt;
        pthread_mutex_lock(&c->mu);
        c->filled = j + 1;
        pthread_cond_broadcast(&c->cv);
        pthread_mutex_unlock(&c->mu);
    }
    pthread_mutex_lock(&c->mu);
    c->recv_done = 1;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    return 0;
}

// Pre-map the ring's buffers once (pmod-b3's patched xdma driver: no pin/map per read). dmabuf: the DRM fd to export
// dumb buffers from, or -1 for memory buffers. Returns 1 when every buffer has a slot, 0 to receive as before; on a
// stock driver (ENOTSUP for a dma-buf) *bounce is set, since read() can't pin a dumb buffer's mapping (EFAULT).
static int premap_ring(card *c, struct fbuf *fb, int drm, int *bounce)
{
    for (int i = 0; i < NBUF; i++)
        for (int k = 0; k < c->parts; k++) {
            struct buf *p = &fb[i].part[k];
            p->slot = -1;
            if (drm >= 0 && drmPrimeHandleToFD(drm, p->handle, DRM_CLOEXEC | DRM_RDWR, &p->dmabuf)) { perror("prime export"); return 0; }
            p->slot = drm >= 0 ? vc2x_map_dmabuf(c->x, p->dmabuf, 0, c->part_bytes) : vc2x_map(c->x, p->map, c->part_bytes);
            if (p->slot < 0) {
                int e = errno;
                if (drm >= 0 && e == ENOTSUP) { *bounce = 1; printf("pre-map: stock xdma driver, using a bounce buffer\n"); }
                else if (e != ENOSYS) printf("pre-map failed (%s), receiving with read()\n", strerror(e));
                for (int a = 0; a <= i; a++) for (int b = 0; b < c->parts; b++) if (fb[a].part[b].slot >= 0) { vc2x_unmap(c->x, fb[a].part[b].slot); fb[a].part[b].slot = -1; }
                return 0;
            }
        }
    return 1;
}

// --headless: the card path without a screen: the same threads and buffer ring into memory, a 50 Hz timer instead of
// the flips; --check compares the pictures of the first pass with the CPU decoder (column halves against the full picture).
static int run_headless(card *c, int HW, int H, int frames, int check, const uint8_t *clip, const size_t *off, const size_t *len)
{
    struct fbuf fb[NBUF];
    for (int i = 0; i < NBUF; i++)
        for (int k = 0; k < c->parts; k++)
            if (posix_memalign((void **)&fb[i].part[k].map, 4096, c->part_bytes)) return 1;
    c->b = fb;
    if (c->premap) { int b = 0; c->premap = premap_ring(c, fb, -1, &b); }
    printf("headless: receive %s\n", c->premap ? "through pre-mapped slots" : c->bounce ? "into a bounce buffer" : "with read()");
    vc2_dec *d = check ? vc2_dec_new(2, 0) : 0;
    const size_t line = vc2x_line_bytes(HW), fline = vc2x_line_bytes(HW * c->parts);
    uint8_t *ref = check ? malloc(vc2x_picture_bytes(HW * c->parts, H)) : 0;
    pthread_t ts, tr;
    double t_begin = now(), c_begin = cpu();
    pthread_create(&tr, 0, card_recv, c);
    pthread_create(&ts, 0, card_send, c);
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    int shown = 0, late = 0, bad = 0, checked = 0;
    for (int i = 0; !stop && i < frames; i++) {
        next.tv_nsec += 1000000000 / FPS;
        if (next.tv_nsec >= 1000000000) { next.tv_sec++; next.tv_nsec -= 1000000000; }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, 0);
        pthread_mutex_lock(&c->mu);
        while (c->filled <= i && !c->recv_done && !stop) { // not there at its refresh: one missed, then wait for it
            late++;
            struct timespec t = next;
            t.tv_nsec += 1000000000 / FPS;
            if (t.tv_nsec >= 1000000000) { t.tv_sec++; t.tv_nsec -= 1000000000; }
            next = t;
            pthread_mutex_unlock(&c->mu);
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, 0);
            pthread_mutex_lock(&c->mu);
        }
        int have = c->filled > i;
        pthread_mutex_unlock(&c->mu);
        if (!have) break;
        if (check && i < c->nu) { // the unit index = the access unit index here (every picture packs)
            vc2_frame f;
            vc2_dec_set_nv20(d, ref, ref + fline, 2 * fline);
            if (vc2_dec_decode(d, clip + off[i], len[i], &f)) { printf("picture %d: CPU decode failed\n", i); bad++; }
            else {
                int ok = 1;
                for (int k = 0; k < c->parts && ok; k++)
                    for (int r = 0; r < 2 * H && ok; r++)
                        ok = !memcmp(fb[i % NBUF].part[k].map + (size_t)r * line, ref + (size_t)r * fline + k * line, line);
                if (!ok) { printf("picture %d: MISMATCH\n", i); bad++; }
                checked++;
            }
        }
        pthread_mutex_lock(&c->mu);
        c->onscreen = i;
        pthread_cond_broadcast(&c->cv);
        pthread_mutex_unlock(&c->mu);
        shown++;
    }
    stop = 1;
    pthread_mutex_lock(&c->mu); pthread_cond_broadcast(&c->cv); pthread_mutex_unlock(&c->mu);
    double wall = now() - t_begin, used = cpu() - c_begin;
    struct vc2x_status st;
    vc2x_status(c->x, &st); // before the reset, which clears the errors
    vc2x_reset(c->x);
    pthread_join(tr, 0); pthread_join(ts, 0);
    printf("headless done: frames %d in %.1f s (%.2f fps), missed refreshes %d, recv avg %.2f ms max %.2f ms per picture, cpu %.2f cores, checked %d, mismatches %d; flags %#x\n",
           shown, wall, shown / wall, late, c->recv_sum / (shown ? shown : 1) * 1e3, c->recv_max * 1e3, used / wall, checked, bad, st.flags);
    if (c->err_send) printf("send failed: %s\n", strerror(c->err_send));
    if (c->err_recv) printf("recv failed: %s\n", strerror(c->err_recv));
    return bad || c->err_recv || c->err_send;
}

int main(int argc, char **argv)
{
    int frames = 3000, threads = 3, cpus[64] = { 4, 5, 6 }, ncpu = 3, gpu = VC2_GPU_OFF, gcpus[64], ngcpu = 0;
    uint32_t conn_id = 224, crtc_id = 93, plane_id = 0;
    const char *in = 0, *fpga = 0;
    int recv_cpu = 4, send_cpu = 5, reads = 1, desc_v = -1, bounce = 0, no_premap = 0, headless = 0, check = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--frames")) { frames = atoi(v); i++; }
        else if (!strcmp(a, "--threads")) { threads = atoi(v); i++; }
        else if (!strcmp(a, "--fpga")) { fpga = v; i++; }
        else if (!strcmp(a, "--recv-cpu")) { recv_cpu = atoi(v); i++; }
        else if (!strcmp(a, "--send-cpu")) { send_cpu = atoi(v); i++; }
        else if (!strcmp(a, "--reads")) { reads = atoi(v); i++; }
        else if (!strcmp(a, "--v0")) desc_v = 0;
        else if (!strcmp(a, "--v1")) desc_v = 1;
        else if (!strcmp(a, "--bounce")) bounce = 1;
        else if (!strcmp(a, "--no-premap")) no_premap = 1;
        else if (!strcmp(a, "--headless")) headless = 1;
        else if (!strcmp(a, "--check")) check = 1;
        else if (!strcmp(a, "--conn")) { conn_id = atoi(v); i++; }
        else if (!strcmp(a, "--crtc")) { crtc_id = atoi(v); i++; }
        else if (!strcmp(a, "--plane")) { plane_id = atoi(v); i++; }
        else if (!strcmp(a, "--gpu")) { gpu = !strcmp(v, "vk") ? VC2_GPU_VULKAN : VC2_GPU_OPENCL; i++; }
        else if (!strcmp(a, "--gpu-cpus")) {
            char *s = strdup(v);
            for (char *t = strtok(s, ","); t && ngcpu < 64; t = strtok(0, ",")) gcpus[ngcpu++] = atoi(t);
            i++;
        }
        else if (!strcmp(a, "--cpus")) {
            char *s = strdup(v);
            ncpu = 0;
            for (char *t = strtok(s, ","); t && ncpu < 64; t = strtok(0, ",")) cpus[ncpu++] = atoi(t);
            i++;
        } else in = a;
    }
    if (!in || reads < 1) { fprintf(stderr, "usage: vc2play [--frames N] [--threads N] [--cpus list] [--conn id --crtc id] [--plane id] file.vc2\n"
                                         "       vc2play --fpga DEV [--recv-cpu C] [--send-cpu C] [--reads N] [--v0|--v1] [--bounce] [--no-premap] ... file.vc2\n"); return 2; }
    if (threads > ncpu) threads = ncpu;
    signal(SIGINT, on_sig); signal(SIGTERM, on_sig);

    FILE *fi = fopen(in, "rb");
    if (!fi) { perror(in); return 1; }
    fseek(fi, 0, SEEK_END);
    size_t len = ftell(fi), pos = 0, n;
    rewind(fi);
    uint8_t *clip = calloc(1, len + VC2_INPUT_PADDING);
    if (fread(clip, 1, len, fi) != len) return 1;
    size_t au_off[4096], au_len[4096];
    int naus = 0;
    while (naus < 4096 && (n = vc2_access_unit(clip + pos, len - pos))) { au_off[naus] = pos; au_len[naus++] = n; pos += n; }
    if (!naus) { fprintf(stderr, "no pictures\n"); return 1; }

    int W, H, HW = 0, parts = 1; // HW: the width of one output part (a 2160p half: 1920)
    vc2_dec *dec = 0;
    vc2_frame f;
    card cd = { 0 };
    if (fpga) {
        vc2x *x = vc2x_open(fpga);
        if (!x) { fprintf(stderr, "vc2x_open %s: %s\n", fpga, strerror(errno)); return 1; }
        struct vc2x_status st;
        if (vc2x_check(x) || vc2x_status(x, &st)) { fprintf(stderr, "%s: no decoder (%s)\n", fpga, strerror(errno)); return 1; }
        vc2_fpga_tx tx = { .halves = 1, .version = desc_v >= 0 ? desc_v : vc2_fpga_desc_version(st.version) };
        unit *u = calloc(naus, sizeof *u);
        int nu = 0;
        for (int i = 0; i < naus; i++) {
            size_t cap = au_len[i] + au_len[i] / 8 + 1024;
            const char *why;
            uint8_t *h = 0;
            if (posix_memalign((void **)&h, 4096, cap)) return 1;
            size_t m = vc2_fpga_pack(&tx, clip + au_off[i], au_len[i], h, cap, &why);
            if (!m) { fprintf(stderr, "picture %d is not for the card: %s\n", i, why); free(h); continue; }
            vc2_fpga_desc d;
            vc2_fpga_desc_read(h, m, &d);
            int hw = d.out_width ? d.out_width : d.width, np = d.out_width ? 2 : 1;
            if (!nu) { HW = hw; parts = np; H = d.height; }
            else if (hw != HW || np != parts || d.height != H) { fprintf(stderr, "the picture size changes: one size per run\n"); return 2; }
            u[nu++] = (unit){ h, m };
        }
        if (!nu) { fprintf(stderr, "nothing for the card in %s\n", in); return 1; }
        W = HW * parts;
        if (H % reads) { fprintf(stderr, "--reads must divide the height %d\n", H); return 2; }
        if (vc2x_reset(x)) { fprintf(stderr, "%s: reset failed (%s)\n", fpga, strerror(errno)); return 1; }
        cd = (card){ .x = x, .u = u, .nu = nu, .frames = frames, .send_cpu = send_cpu, .recv_cpu = recv_cpu, .parts = parts,
                     .reads = reads, .part_bytes = vc2x_picture_bytes(HW, H), .onscreen = -1, .premap = !bounce && !no_premap };
        pthread_mutex_init(&cd.mu, 0); pthread_cond_init(&cd.cv, 0);
        if (bounce && posix_memalign((void **)&cd.bounce, 4096, cd.part_bytes)) return 1;
        printf("card %s: version %08x, descriptor v%d, %d units, output %d x %dx%d NV20 (interleaved), %zu bytes per read\n", fpga,
               st.version, tx.version, nu, parts, HW, H, cd.part_bytes / reads);
    } else {
        cpu_set_t set;
        CPU_ZERO(&set); CPU_SET(cpus[0], &set);
        sched_setaffinity(0, sizeof set, &set);
        dec = vc2_dec_new(threads, cpus);
        if (gpu && vc2_dec_set_gpu(dec, gpu, ngcpu ? gcpus : 0, ngcpu)) { fprintf(stderr, "this build has no such GPU backend (make GPU=cl|vk)\n"); return 2; }
        if (vc2_dec_begin(dec, clip, au_len[0], &f) || f.chroma != 1 || f.bit_depth != 10) { fprintf(stderr, "need a 4:2:2 10-bit stream\n"); return 1; }
        W = f.width; H = f.height;
    }

    if (fpga && headless) return run_headless(&cd, HW, H, frames, check, clip, au_off, au_len);
    int fd = open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
    if (fd < 0 || drmSetMaster(fd)) { perror("drm master (desktop still running?)"); return 1; }
    drmSetClientCap(fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
    drmModeConnector *conn = drmModeGetConnector(fd, conn_id);
    if (!conn || conn->connection != DRM_MODE_CONNECTED || !conn->count_modes) { fprintf(stderr, "connector %u\n", conn_id); return 1; }
    int want_w = W, want_h = H, want_hz = FPS;
    if (getenv("VC2_MODE")) sscanf(getenv("VC2_MODE"), "%dx%d@%d", &want_w, &want_h, &want_hz);
    drmModeModeInfo mode = conn->modes[0];
    for (int i = 0; i < conn->count_modes; i++)
        if (conn->modes[i].hdisplay == want_w && conn->modes[i].vdisplay == want_h && (int)conn->modes[i].vrefresh == want_hz) {
            mode = conn->modes[i];
            break;
        }
    int vsync = mode.vrefresh == FPS, crtc_index = -1; // vblank pacing when the screen runs at the clip's rate
    drmModeRes *res = drmModeGetResources(fd);
    for (int i = 0; res && i < res->count_crtcs; i++)
        if (res->crtcs[i] == crtc_id) crtc_index = i;
    if (crtc_index < 0) vsync = 0;

    struct buf bg; // black primary at the screen's mode, then the video on that plane
    if (dumb(fd, mode.hdisplay, mode.vdisplay, 32, &bg) ||
        drmModeAddFB(fd, mode.hdisplay, mode.vdisplay, 24, 32, bg.pitch, bg.handle, &bg.fb) ||
        drmModeSetCrtc(fd, crtc_id, bg.fb, 0, 0, &conn_id, 1, &mode)) { perror("set crtc"); return 1; }
    if (!plane_id) {
        drmModePlaneRes *pr = drmModeGetPlaneResources(fd);
        for (uint32_t i = 0; pr && i < pr->count_planes && !plane_id; i++) {
            drmModePlane *pl = drmModeGetPlane(fd, pr->planes[i]);
            if (pl && pl->crtc_id == crtc_id && pl->fb_id == bg.fb) plane_id = pl->plane_id;
            drmModeFreePlane(pl);
        }
        if (!plane_id) { fprintf(stderr, "no primary plane on crtc %u\n", crtc_id); return 1; }
    }
    uint32_t dw = mode.hdisplay, dh = (uint32_t)((uint64_t)dw * H / W); // fit into the screen, letterboxed
    if (dh > mode.vdisplay) { dh = mode.vdisplay; dw = (uint32_t)((uint64_t)dh * W / H); }
    int32_t dx = (mode.hdisplay - dw) / 2, dy = (mode.vdisplay - dh) / 2;
    if (fpga) {
        // the card's interleaved NV20: Y line, CbCr line, ...: one buffer per part, Y at 0 and CbCr at one line, both
        // with a pitch of two lines
        struct fbuf fb[NBUF];
        const uint32_t line = vc2x_line_bytes(HW);
        for (int i = 0; i < NBUF; i++)
            for (int k = 0; k < parts; k++) {
                struct buf *p = &fb[i].part[k];
                if (dumb(fd, 2 * line, H, 8, p)) { perror("dumb"); return 1; }
                if (p->pitch != 2 * line) { fprintf(stderr, "dumb pitch %u, need %u\n", p->pitch, 2 * line); return 1; }
                uint32_t h[4] = { p->handle, p->handle }, pp[4] = { 2 * line, 2 * line }, o[4] = { 0, line };
                if (drmModeAddFB2(fd, HW, H, DRM_FORMAT_NV20, h, pp, o, &p->fb, 0)) { perror("addfb2 NV20 (interleaved)"); return 1; }
            }
        uint32_t planes[2] = { plane_id, 0 };
        if (parts == 2) { // a free NV20 plane for the right half
            drmModePlaneRes *pr = drmModeGetPlaneResources(fd);
            for (uint32_t i = 0; pr && i < pr->count_planes && !planes[1]; i++) {
                drmModePlane *pl = drmModeGetPlane(fd, pr->planes[i]);
                int ok = pl && pl->plane_id != plane_id && !pl->crtc_id && (pl->possible_crtcs >> crtc_index & 1);
                for (uint32_t k = 0; ok && k < pl->count_formats; k++)
                    if (pl->formats[k] == DRM_FORMAT_NV20) { planes[1] = pl->plane_id; break; }
                drmModeFreePlane(pl);
            }
            if (!planes[1]) { fprintf(stderr, "no free NV20 plane for the right half\n"); return 1; }
        }
        if (drmSetClientCap(fd, DRM_CLIENT_CAP_ATOMIC, 1)) { perror("atomic"); return 1; }
        static const char *pn[] = { "FB_ID", "CRTC_ID", "SRC_X", "SRC_Y", "SRC_W", "SRC_H", "CRTC_X", "CRTC_Y", "CRTC_W", "CRTC_H" };
        uint32_t pid[2][10];
        for (int k = 0; k < parts; k++)
            for (int q = 0; q < 10; q++)
                if (!(pid[k][q] = prop_id(fd, planes[k], DRM_MODE_OBJECT_PLANE, pn[q]))) { fprintf(stderr, "plane %u has no %s\n", planes[k], pn[q]); return 1; }
        uint32_t pw = dw / parts;
        printf("%dx%d from the card as %d part(s); mode %ux%u@%u, planes %u%s%.0u -> %ux%u+%d+%d, recv cpu %d, send cpu %d, %s\n", W, H, parts,
               mode.hdisplay, mode.vdisplay, mode.vrefresh, planes[0], parts == 2 ? " + " : "", planes[1], dw, dh, dx, dy, recv_cpu,
               send_cpu, bounce ? "bounce buffer" : "straight into the scanout buffers");
        cd.b = fb;
        if (cd.premap) {
            int b = 0; cd.premap = premap_ring(&cd, fb, fd, &b);
            if (b && !cd.bounce && posix_memalign((void **)&cd.bounce, 4096, cd.part_bytes)) return 1;
            if (b) bounce = 1;
        }
        printf("receive: %s\n", cd.premap ? "pre-mapped dma-bufs (one ioctl per read)" : cd.bounce ? "bounce buffer + copy" : "read() into the scanout buffers");
        pthread_t ts, tr;
        double t_begin = now(), c_begin = cpu(), tprev = 0;
        pthread_create(&tr, 0, card_recv, &cd);
        pthread_create(&ts, 0, card_send, &cd);
        int shown = 0, late = 0;
        for (int i = 0; !stop && i < frames; i++) {
            pthread_mutex_lock(&cd.mu);
            while (cd.filled <= i && !cd.recv_done && !stop) pthread_cond_wait(&cd.cv, &cd.mu);
            int have = cd.filled > i;
            pthread_mutex_unlock(&cd.mu);
            if (!have) break;
            drmModeAtomicReq *rq = drmModeAtomicAlloc();
            for (int k = 0; k < parts; k++) {
                uint64_t v[10] = { fb[i % NBUF].part[k].fb, crtc_id, 0, 0, (uint64_t)HW << 16, (uint64_t)H << 16,
                                   (uint64_t)(dx + k * pw), (uint64_t)dy, k == parts - 1 ? dw - k * pw : pw, dh };
                for (int q = 0; q < 10; q++) drmModeAtomicAddProperty(rq, planes[k], pid[k][q], v[q]);
            }
            int rc = drmModeAtomicCommit(fd, rq, 0, 0); // blocking: returns once shown
            drmModeAtomicFree(rq);
            if (rc) { perror("atomic commit"); stop = 1; break; }
            double t = now();
            if (shown && t - tprev > 1.5 / mode.vrefresh) late += (int)((t - tprev) * mode.vrefresh + 0.5) - 1; // refreshes without a new picture
            tprev = t;
            pthread_mutex_lock(&cd.mu);
            cd.onscreen = i;
            pthread_cond_broadcast(&cd.cv);
            pthread_mutex_unlock(&cd.mu);
            if (++shown % 500 == 0) {
                printf("frames %d missed %d recv avg %.2f ms max %.2f ms\n", shown, late, cd.recv_sum / shown * 1e3, cd.recv_max * 1e3);
                fflush(stdout);
            }
        }
        stop = 1;
        pthread_mutex_lock(&cd.mu); pthread_cond_broadcast(&cd.cv); pthread_mutex_unlock(&cd.mu);
        double wall = now() - t_begin, cpus_used = cpu() - c_begin;
        struct vc2x_status st;
        vc2x_status(cd.x, &st); // before the reset, which clears the errors
        vc2x_reset(cd.x); // unblocks a send or receive still waiting on the card
        pthread_join(tr, 0); pthread_join(ts, 0);
        printf("done: frames %d in %.1f s (%.2f fps), missed refreshes %d, recv avg %.2f ms max %.2f ms per picture, cpu %.2f cores; flags %#x pictures_done %u\n",
               shown, wall, shown / wall, late, cd.recv_sum / (shown ? shown : 1) * 1e3, cd.recv_max * 1e3, cpus_used / wall, st.flags, st.pictures_done);
        if (cd.err_send) printf("send failed: %s\n", strerror(cd.err_send));
        if (cd.err_recv) printf("recv failed: %s%s\n", strerror(cd.err_recv), cd.err_recv == EFAULT ? " (try --bounce)" : cd.err_recv == EIO ? " (the card stopped: FLAGS)" : "");
        for (int k = 0; k < parts; k++) drmModeSetPlane(fd, planes[k], crtc_id, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        drmDropMaster(fd);
        vc2x_close(cd.x);
        return cd.err_recv || cd.err_send;
    }
    struct buf b[NBUF];
    for (int i = 0; i < NBUF; i++) {
        if (dumb(fd, W * 10 / 8, H * 2 + 1, 8, &b[i])) { perror("dumb"); return 1; } // 10 bits per sample, Y and CbCr lines alike
        uint32_t h[4] = { b[i].handle, b[i].handle }, p[4] = { b[i].pitch, b[i].pitch }, o[4] = { 0, b[i].pitch * H };
        if (drmModeAddFB2(fd, W, H, DRM_FORMAT_NV20, h, p, o, &b[i].fb, 0)) { perror("addfb2 NV20"); return 1; }
        b[i].dmabuf = -1;
        if (gpu && drmPrimeHandleToFD(fd, b[i].handle, DRM_CLOEXEC | DRM_RDWR, &b[i].dmabuf)) { perror("prime export"); return 1; }
    }
    printf("%dx%d, %d threads; mode %ux%u@%u, plane %u -> %ux%u+%d+%d, paced by %s\n", W, H, threads, mode.hdisplay, mode.vdisplay,
           mode.vrefresh, plane_id, dw, dh, dx, dy, vsync ? "vblank" : "timer");

    // GPU path: a second of decoding before the show starts, into every buffer once at least, so that the GPU's
    // clock governor is up (it idles at 300 MHz) and the buffers are imported
    for (int i = 0; gpu && !stop && i < FPS; i++) {
        struct buf *cur = &b[i % NBUF];
        vc2_dec_set_nv20(dec, cur->map, cur->map + (size_t)cur->pitch * H, cur->pitch);
        vc2_dec_set_nv20_dmabuf(dec, cur->dmabuf, 0, (size_t)cur->pitch * H, cur->pitch);
        if (vc2_dec_decode(dec, clip + au_off[i % naus], au_len[i % naus], &f)) { fprintf(stderr, "decode error\n"); return 1; }
    }
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    double dec_sum = 0, dec_max = 0, gpu_sum = 0, t_begin = now(), c_begin = cpu();
    int shown = 0, late = 0;
    unsigned last_seq = 0;
    for (int i = 0; !stop && i < frames; i++) {
        struct buf *cur = &b[i % NBUF];
        double t0 = now();
        vc2_dec_set_nv20(dec, cur->map, cur->map + (size_t)cur->pitch * H, cur->pitch);
        if (gpu) vc2_dec_set_nv20_dmabuf(dec, cur->dmabuf, 0, (size_t)cur->pitch * H, cur->pitch);
        if (vc2_dec_decode(dec, clip + au_off[i % naus], au_len[i % naus], &f)) { fprintf(stderr, "decode error\n"); break; }
        double dt = now() - t0;
        dec_sum += dt; if (dt > dec_max) dec_max = dt;
        gpu_sum += vc2_dec_gpu_time(dec);
        next.tv_nsec += 1000000000 / FPS;
        if (next.tv_nsec >= 1000000000) { next.tv_sec++; next.tv_nsec -= 1000000000; }
        if (vsync) {
            drmVBlank vb = { .request = { .type = DRM_VBLANK_RELATIVE | (crtc_index << DRM_VBLANK_HIGH_CRTC_SHIFT), .sequence = 1 } };
            if (drmWaitVBlank(fd, &vb)) { perror("vblank"); break; }
            if (last_seq && vb.reply.sequence != last_seq + 1) late += vb.reply.sequence - last_seq - 1; // refreshes without a new frame
            last_seq = vb.reply.sequence;
        } else {
            struct timespec t;
            clock_gettime(CLOCK_MONOTONIC, &t);
            if (t.tv_sec > next.tv_sec || (t.tv_sec == next.tv_sec && t.tv_nsec > next.tv_nsec)) late++;
            else clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, 0);
        }
        if (drmModeSetPlane(fd, plane_id, crtc_id, cur->fb, 0, dx, dy, dw, dh, 0, 0, W << 16, H << 16)) { perror("setplane"); break; }
        if (++shown % 500 == 0) {
            printf("frames %d missed %d decode avg %.2f ms max %.2f ms\n", shown, late, dec_sum / shown * 1e3, dec_max * 1e3);
            fflush(stdout);
        }
    }
    double wall = now() - t_begin;
    printf("done: frames %d in %.1f s (%.2f fps), missed vblanks %d, decode avg %.2f ms max %.2f ms, cpu %.2f ms/frame (%.2f cores)\n", shown, wall,
           shown / wall, late, dec_sum / (shown ? shown : 1) * 1e3, dec_max * 1e3, (cpu() - c_begin) / (shown ? shown : 1) * 1e3, (cpu() - c_begin) / wall);
    if (vc2_dec_gpu_active(dec)) printf("gpu path %s, gpu busy %.2f ms/frame\n", vc2_dec_gpu_active(dec) == VC2_GPU_VULKAN ? "Vulkan" : "OpenCL", gpu_sum / (shown ? shown : 1) * 1e3);
    drmModeSetPlane(fd, plane_id, crtc_id, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    drmDropMaster(fd);
    return 0;
}
