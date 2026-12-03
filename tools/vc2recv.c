// vc2recv: receives a VC-2 RTP stream (RFC 8450) on a UDP port, decodes it as the packets arrive and reports the
// latency. Binds 127.0.0.1 unless --bind names a local unicast address (or 0.0.0.0).
//   vc2recv [--bind 127.0.0.1] [--port 5004] [--frames 500] [--reorder 8] [--cpu N] [--threads 1] [--cpus a,b]
//           [--out f.yuv] [--out-frames 4] [--out-skip 0]
// Latency per frame: from the arrival of its first packet to its last line being decoded, and from the
// arrival of its last packet to the same. Over a network also the arrival jitter: the spread of the first
// packets' arrival around the 90 kHz timestamps (no common clock needed, only the same rate).
// --media-clock PATH (or MXL_MEDIA_CLOCK), [--tai-minus-wire S]: with the sender on the same PTP time, also the
// absolute latency from each frame's RTP time (its slot at the sender) to its first packet and to its last line.
#define _GNU_SOURCE
#include "../lib/vc2.h"
#include "../lib/vc2_mclk.h"
#include <arpa/inet.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static vc2_mclk *mc;
static int wire_shift;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double cpu(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv)
{
    int port = 5004, frames = 500, reorder = 8, pin = -1, out_frames = 4, out_skip = 0, threads = 1, cpus[64], ncpu = 0;
    const char *out = 0, *bind_ip = "127.0.0.1", *mclk = getenv("MXL_MEDIA_CLOCK");
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--port")) { port = atoi(v); i++; }
        else if (!strcmp(a, "--frames")) { frames = atoi(v); i++; }
        else if (!strcmp(a, "--reorder")) { reorder = atoi(v); i++; }
        else if (!strcmp(a, "--cpu")) { pin = atoi(v); i++; }
        else if (!strcmp(a, "--out")) { out = v; i++; }
        else if (!strcmp(a, "--out-frames")) { out_frames = atoi(v); i++; }
        else if (!strcmp(a, "--out-skip")) { out_skip = atoi(v); i++; }
        else if (!strcmp(a, "--bind")) { bind_ip = v; i++; }
        else if (!strcmp(a, "--media-clock")) { mclk = v; i++; }
        else if (!strcmp(a, "--tai-minus-wire")) { wire_shift = atoi(v); i++; }
        else if (!strcmp(a, "--threads")) { threads = atoi(v); i++; }
        else if (!strcmp(a, "--cpus")) { for (const char *c = v; *c && ncpu < 64;) { cpus[ncpu++] = atoi(c); while (*c && *c != ',') c++; if (*c) c++; } i++; }
    }
    if (threads < 1 || (ncpu && ncpu < threads)) { fprintf(stderr, "--threads / --cpus\n"); return 2; }
    if (mclk && *mclk && !(mc = vc2_mclk_open(mclk))) return 2;
    if (pin >= 0) { cpu_set_t set; CPU_ZERO(&set); CPU_SET(pin, &set); sched_setaffinity(0, sizeof set, &set); }
    int fd = socket(AF_INET, SOCK_DGRAM, 0), rcvbuf = 8 << 20;
    struct sockaddr_in me = { .sin_family = AF_INET, .sin_port = htons(port) };
    if (inet_pton(AF_INET, bind_ip, &me.sin_addr) != 1 || (ntohl(me.sin_addr.s_addr) >> 28) == 14) { fprintf(stderr, "--bind: a local unicast IPv4 address\n"); return 2; }
    struct timeval tv = { 0, 100000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);
    setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &rcvbuf, sizeof rcvbuf); // beyond net.core.rmem_max: needs CAP_NET_ADMIN
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    if (bind(fd, (struct sockaddr *)&me, sizeof me)) { perror("bind"); return 1; }
    vc2_dec *d = vc2_dec_new(threads, ncpu ? cpus : 0);
    vc2_rtp_rx *rx = vc2_rtp_rx_new(d, reorder);
    FILE *fo = out ? fopen(out, "wb") : 0;
    uint8_t pkt[9216];
    uint32_t cur_ts = 0, ts0 = 0;
    double rtp_s = 0, a_sum = 0, a_min = 1e9, a_max = -1e9, d_sum = 0, d_min = 1e9, d_max = -1e9; // --media-clock latencies, s
    long a_n = 0, d_n = 0;
    double jmin = 1e9, jmax = -1e9, jsum = 0, jsq = 0; // first-packet arrival minus its timestamp, against the first frame
    long jn = 0;
    double t_first = 0, l1 = 0, l1max = 0, l2 = 0, l2max = 0, c0 = cpu(), t_begin = 0;
    int got = 0, idle = 0, any = 0;
    uint8_t *keep = 0;
    size_t keep_n = 0;
    while (got < frames) {
        ssize_t n = recv(fd, pkt, sizeof pkt, 0);
        double t = now();
        vc2_frame f;
        int done;
        if (n < 16) { // timeout: close what is open; stop after 3 s of silence once the stream has started
            done = vc2_rtp_rx_flush(rx, &f);
            if (any && ++idle > 30) break;
        } else {
            uint32_t ts = (uint32_t)pkt[4] << 24 | pkt[5] << 16 | pkt[6] << 8 | pkt[7];
            if (!any) { any = 1; t_begin = t; c0 = cpu(); ts0 = ts; }
            if (jn == 0 || ts != cur_ts) {
                cur_ts = ts; t_first = t;
                if (mc) { // the frame's RTP time, unwrapped around media time now (minus the wire shift)
                    double m = vc2_mclk_now_ns(mc) * 1e-9 - wire_shift;
                    uint32_t now90 = (uint32_t)(uint64_t)(m * 90000.0);
                    double lat = (double)(int32_t)(now90 - ts) / 90000.0;
                    rtp_s = m - lat; a_sum += lat; a_n++; if (lat < a_min) a_min = lat; if (lat > a_max) a_max = lat;
                }
                double j = (t - t_begin) - (double)(uint32_t)(ts - ts0) / 90000.0;
                jsum += j; jsq += j * j; jn++;
                if (j < jmin) jmin = j;
                if (j > jmax) jmax = j;
            }
            idle = 0;
            done = vc2_rtp_rx_packet(rx, pkt, n, &f);
        }
        if (!done) continue;
        double t2 = now(), a = t2 - t_first, b = t2 - t;
        if (mc && got > 0) { double l = vc2_mclk_now_ns(mc) * 1e-9 - wire_shift - rtp_s; d_sum += l; d_n++; if (l < d_min) d_min = l; if (l > d_max) d_max = l; }
        // a frame closed by the first packet of the next one (its end was lost) is timed from that packet
        if (got > 0) { l1 += a; if (a > l1max) l1max = a; l2 += b; if (b > l2max) l2max = b; }
        if (fo && got >= out_skip && got < out_skip + out_frames) { // kept in memory and written at the end, not to stall the receiver
            size_t fsz = ((size_t)f.width * f.height + 2 * (size_t)(f.chroma ? f.width / 2 : f.width) * (f.chroma == 2 ? f.height / 2 : f.height)) * 2;
            if (!keep) keep = malloc(fsz * out_frames);
            for (int c = 0; c < 3; c++) {
                int w = c && f.chroma ? f.width / 2 : f.width, h = c && f.chroma == 2 ? f.height / 2 : f.height;
                for (int y = 0; y < h; y++) { memcpy(keep + keep_n, f.plane[c] + (size_t)y * f.stride[c], (size_t)w * 2); keep_n += (size_t)w * 2; }
            }
        }
        got++;
    }
    const vc2_rtp_stats *s = vc2_rtp_rx_stats(rx);
    int m = got > 1 ? got - 1 : 1;
    printf("frames %d  packets %llu  lost %llu  late %llu  concealed slices %llu  dropped frames %llu\n", got, (unsigned long long)s->packets,
           (unsigned long long)s->lost, (unsigned long long)s->late, (unsigned long long)s->concealed_slices, (unsigned long long)s->dropped_frames);
    printf("first packet -> last line: avg %.2f max %.2f ms; last packet -> last line: avg %.2f max %.2f ms; cpu %.2f ms/frame over %.1f s\n",
           l1 / m * 1e3, l1max * 1e3, l2 / m * 1e3, l2max * 1e3, (cpu() - c0) / (got ? got : 1) * 1e3, now() - t_begin);
    if (jn > 1) {
        double mean = jsum / jn, sd = jsq / jn - mean * mean;
        printf("first-packet arrival against the timestamps: spread %.2f ms (min %.2f, max %.2f, sd %.3f ms; drift included)\n",
               (jmax - jmin) * 1e3, jmin * 1e3, jmax * 1e3, (sd > 0 ? __builtin_sqrt(sd) : 0) * 1e3);
    }
    if (a_n && d_n)
        printf("media clock: RTP time -> first packet avg %.3f ms (min %.3f, max %.3f); RTP time -> last line avg %.3f ms (min %.3f, max %.3f)\n",
               a_sum / a_n * 1e3, a_min * 1e3, a_max * 1e3, d_sum / d_n * 1e3, d_min * 1e3, d_max * 1e3);
    if (fo) { fwrite(keep, 1, keep_n, fo); fclose(fo); }
    return 0;
}
