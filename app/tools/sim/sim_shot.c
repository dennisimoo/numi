/* Simulator-only helper: dump the 320x240 EADK framebuffer to a PNG.
 * Used for headless screenshots (the Epsilon simulator's own --take-screenshot
 * only fires on state-file events, which external apps don't consume).
 * Built only for PLATFORM=simulator; links against the host zlib. */
#include <eadk.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include "sim_shot.h"

static void put32(unsigned char *p, uint32_t v) {
  p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v;
}

static void chunk(FILE *f, const char *type, const unsigned char *data, uint32_t len) {
  unsigned char hdr[8];
  put32(hdr, len);
  memcpy(hdr + 4, type, 4);
  fwrite(hdr, 1, 8, f);
  if (len) fwrite(data, 1, len, f);
  uLong crc = crc32(0, (const Bytef *)type, 4);
  if (len) crc = crc32(crc, data, len);
  unsigned char c[4];
  put32(c, (uint32_t)crc);
  fwrite(c, 1, 4, f);
}

int sim_shot_png(const char *path) {
  const int W = EADK_SCREEN_WIDTH, H = EADK_SCREEN_HEIGHT;
  eadk_color_t *px = malloc(sizeof(eadk_color_t) * W * H);
  unsigned char *raw = malloc((size_t)(W * 3 + 1) * H);
  if (!px || !raw) return -1;
  eadk_display_pull_rect(eadk_screen_rect, px);
  for (int y = 0; y < H; y++) {
    unsigned char *r = raw + (size_t)y * (W * 3 + 1);
    *r++ = 0;
    for (int x = 0; x < W; x++) {
      eadk_color_t c = px[y * W + x];
      unsigned R = (c >> 11) & 0x1F, G = (c >> 5) & 0x3F, B = c & 0x1F;
      *r++ = (R << 3) | (R >> 2);
      *r++ = (G << 2) | (G >> 4);
      *r++ = (B << 3) | (B >> 2);
    }
  }
  uLongf zlen = compressBound((uLong)(W * 3 + 1) * H);
  unsigned char *z = malloc(zlen);
  compress2(z, &zlen, raw, (uLong)(W * 3 + 1) * H, 9);
  FILE *f = fopen(path, "wb");
  if (!f) return -1;
  fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
  unsigned char ihdr[13];
  put32(ihdr, W); put32(ihdr + 4, H);
  ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  chunk(f, "IHDR", ihdr, 13);
  chunk(f, "IDAT", z, (uint32_t)zlen);
  chunk(f, "IEND", NULL, 0);
  fclose(f);
  free(px); free(raw); free(z);
  return 0;
}
