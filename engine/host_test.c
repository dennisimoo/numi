/* Host test: load numi.bin, test the calculator, then chat with prompts from argv. */
#include "numi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void out(const char *t, void *c) { (void)c; fputs(t, stdout); fflush(stdout); }

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s numi.bin [prompts...]\n", argv[0]); return 1; }
  FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t *blob = malloc(n); fread(blob, 1, n, f); fclose(f);
  int r = numi_init(blob); if (r) { fprintf(stderr, "init failed %d\n", r); return 1; }
  if (argc >= 3 && !strcmp(argv[2], "--tok")) {
    extern int numi_debug_encode(const char *, int *, int);
    char buf[512]; int t[400];
    while (fgets(buf, sizeof buf, stdin)) { buf[strcspn(buf, "\n")] = 0; int k = numi_debug_encode(buf, t, 400);
      for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", t[i]); printf("\n"); }
    return 0;
  }
  if (argc >= 3 && !strcmp(argv[2], "--calc")) {
    char buf[256], res[64];
    while (fgets(buf, sizeof buf, stdin)) { buf[strcspn(buf, "\n")] = 0; numi_calc(buf, res, 64); printf("%s\n", res); }
    return 0;
  }
  for (int i = 2; i < argc; i++) {
    numi_reset();
    printf("Q: %s\nA: ", argv[i]);
    clock_t t0 = clock(); int ng = numi_reply(argv[i], out, 0);
    double s = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("\n   (%d tokens, %.2fs)\n\n", ng, s);
  }
  return 0;
}
