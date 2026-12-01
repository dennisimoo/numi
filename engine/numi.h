#ifndef NUMI_H
#define NUMI_H
#include <stdint.h>

/* Numi: tiny on-device chat model with a calculator tool. Weights stay in flash (the blob);
   RAM use is ~60-80 KB (int8 KV cache + small activation buffers), allocated in numi_init. */

typedef void (*numi_text_cb)(const char *text, void *ctx);

int  numi_init(const uint8_t *model_blob);   /* 0 on success */
void numi_reset(void);                       /* forget the conversation */
/* Generate a reply. Streams visible text through on_text. Tool calls are shown as " [expr = result] ".
   Returns number of tokens generated, or <0 on error. */
int  numi_reply(const char *user, numi_text_cb on_text, void *ctx);
/* Calculator tool (also usable directly): evaluates expr, writes result text like Python calc.run. */
void numi_calc(const char *expr, char *out, int outlen);
/* Optional: called between tokens; return nonzero to stop generation early. */
extern int (*numi_should_stop)(void);

#endif
