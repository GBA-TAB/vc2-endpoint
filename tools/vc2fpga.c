// vc2fpga: the H2C stream for a hardware VC-2 decoder (docs/FPGA.md section 9), and its check.
//   vc2fpga [--halves [--v1]] in.vc2 [out.h2c [pictures]]
// Packs every access unit into a descriptor + slice bytes (written to out.h2c, the bytes the host sends the card),
// then decodes each one twice: from the original stream, and from a stream the card model rebuilds out of the
// descriptor and slice bytes alone. The pictures must be identical. Prints one line per picture.
// --halves: a 3840x2160 picture goes as two 2048-wide half units with the crop (descriptor v0, as rm_uhd takes it;
// --v1 for version 1); each half, decoded from the card model and cropped, must equal its 1920 columns of the full
// picture.
#include "../lib/vc2_fpga.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int same_frame(const vc2_frame *a, const vc2_frame *b)
{
    if (a->width != b->width || a->height != b->height || a->chroma != b->chroma) return 0;
    for (int c = 0; c < 3; c++) {
        int w = c && a->chroma ? a->width / 2 : a->width, h = c && a->chroma == 2 ? a->height / 2 : a->height;
        for (int y = 0; y < h; y++)
            if (memcmp(a->plane[c] + (size_t)y * a->stride[c], b->plane[c] + (size_t)y * b->stride[c], (size_t)w * 2)) return 0;
    }
    return 1;
}

// columns [bx, bx + w) of b against [ax, ax + w) of a (luma samples; 4:2:2 chroma at half)
static int same_cols(const vc2_frame *a, int ax, const vc2_frame *b, int bx, int w)
{
    if (a->height != b->height || a->chroma != b->chroma || a->chroma != 1) return 0;
    for (int c = 0; c < 3; c++) {
        int s = c ? 2 : 1;
        for (int y = 0; y < a->height; y++)
            if (memcmp(a->plane[c] + (size_t)y * a->stride[c] + ax / s,   // plane is uint16_t *, stride in samples
                       b->plane[c] + (size_t)y * b->stride[c] + bx / s, (size_t)(w / s) * 2)) {
                if (getenv("VC2FPGA_DEBUG")) {
                    const uint16_t *pa = (const uint16_t *)(a->plane[c] + (size_t)y * a->stride[c]) + ax / s,
                                   *pb = (const uint16_t *)(b->plane[c] + (size_t)y * b->stride[c]) + bx / s;
                    int x = 0;
                    while (x < w / s && pa[x] == pb[x]) x++;
                    fprintf(stderr, "  first difference: plane %d row %d col %d (of %d): full %u half %u\n", c, y, x, w / s, pa[x], pb[x]);
                }
                return 0;
            }
    }
    return 1;
}

int main(int argc, char **argv)
{
    int halves = 0, v1 = 0;
    while (argc > 1 && argv[1][0] == '-' && argv[1][1] == '-') {
        if (!strcmp(argv[1], "--halves")) halves = 1;
        else if (!strcmp(argv[1], "--v1")) v1 = 1;
        else { fprintf(stderr, "unknown option %s\n", argv[1]); return 2; }
        argv++; argc--;
    }
    if (argc < 2) { fprintf(stderr, "usage: vc2fpga [--halves [--v1]] in.vc2 [out.h2c [pictures]]\n"); return 2; }
    FILE *fi = fopen(argv[1], "rb"), *fo = argc > 2 ? fopen(argv[2], "wb") : 0;
    if (!fi || (argc > 2 && !fo)) { perror("open"); return 1; }
    fseek(fi, 0, SEEK_END);
    size_t len = ftell(fi);
    rewind(fi);
    uint8_t *buf = calloc(1, len + VC2_INPUT_PADDING);
    if (fread(buf, 1, len, fi) != len) return 1;
    vc2_dec *da = vc2_dec_new(1, 0), *db = vc2_dec_new(1, 0);
    vc2_fpga_tx tx = { .halves = halves, .version = v1 };
    size_t pos = 0, n, cap = 0, total = 0;
    uint8_t *h2c = 0, *au = 0;
    int frames = 0, bad = 0, skipped = 0, maxp = argc > 3 ? atoi(argv[3]) : 0;
    while ((!maxp || frames < maxp) && (n = vc2_access_unit(buf + pos, len - pos))) {
        if (n + n / 8 + 1024 > cap) { // halves send the two overlap slice columns twice
            cap = n + n / 8 + 1024;
            free(h2c); free(au);
            h2c = calloc(1, cap); au = calloc(1, cap + VC2_INPUT_PADDING);
        }
        const char *why;
        size_t m = vc2_fpga_pack(&tx, buf + pos, n, h2c, cap, &why);
        if (!m) {
            printf("frame %d: not for the card: %s\n", frames, why);
            skipped++;
        } else if (halves && (h2c[58] | h2c[59])) { // out_width set: the picture went as two half units
            // two half units: decode the full picture once, each half from the card model, compare the crops
            vc2_frame fa;
            int ok = !vc2_dec_decode(da, buf + pos, n, &fa);
            size_t o = 0;
            int dx = 0;
            for (int h = 0; h < 2 && ok; h++) {
                vc2_fpga_desc d;
                if (vc2_fpga_desc_read(h2c + o, m - o, &d)) { ok = 0; break; }
                size_t un = (VC2_FPGA_DESC_LEN + d.slice_bytes + VC2_FPGA_ALIGN - 1) & ~(size_t)(VC2_FPGA_ALIGN - 1);
                size_t k = vc2_fpga_model_au(h2c + o, m - o, au, cap);
                vc2_frame fb;
                ok = k && !vc2_dec_decode(db, au, k, &fb) && fb.width == d.width &&
                     same_cols(&fa, dx, &fb, d.crop_x0, d.out_width);
                printf("frame %d half %d: %s  unit %zu bytes (slices %u)  v%d  %dx%d slices %dx%d  crop %d+%d -> cols %d..%d  pic %u count %u%s\n",
                       frames, h, ok ? "ok" : "MISMATCH", un, d.slice_bytes, d.version, d.width, d.height, d.slices_x,
                       d.slices_y, d.crop_x0, d.out_width, dx, dx + d.out_width - 1, d.picture_number, d.au_index,
                       d.flags & VC2_FPGA_NEW_SEQ ? " NEW_SEQ" : "");
                dx += d.out_width;
                o += un;
            }
            ok = ok && o == m && dx == fa.width;
            bad += !ok;
            if (fo && fwrite(h2c, 1, m, fo) != m) { perror("write"); return 1; }
            total += m;
        } else {
            vc2_fpga_desc d;
            vc2_fpga_desc_read(h2c, m, &d);
            size_t k = vc2_fpga_model_au(h2c, m, au, cap);
            vc2_frame fa, fb;
            int ok = k && !vc2_dec_decode(da, buf + pos, n, &fa) && !vc2_dec_decode(db, au, k, &fb) && same_frame(&fa, &fb);
            printf("frame %d: %s  h2c %zu bytes (slices %u)  pic %u  seq %u%s  %dx%d slices %dx%d scaler %d\n", frames,
                   ok ? "ok" : "MISMATCH", m, d.slice_bytes, d.picture_number, d.seq_count,
                   d.flags & VC2_FPGA_NEW_SEQ ? " NEW_SEQ" : "", d.width, d.height, d.slices_x, d.slices_y, d.size_scaler);
            bad += !ok;
            if (fo && fwrite(h2c, 1, m, fo) != m) { perror("write"); return 1; }
            total += m;
        }
        pos += n; frames++;
    }
    if (fo) fclose(fo);
    fprintf(stderr, "%d pictures, %d not for the card, %d mismatches, %zu H2C bytes\n", frames, skipped, bad, total);
    return frames && !bad ? (skipped ? 3 : 0) : 1;
}
