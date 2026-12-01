/* Stub implementation of the Numi engine API (engine/numi.h).
 * Lets the chat UI build and run before the real inference engine exists.
 * It "streams" canned replies word by word with a small delay, and uses a tiny
 * expression evaluator so calculator-style questions show a tool-call line. */
#include <eadk.h>
#include <stddef.h>
#include <string.h>

#include "numi.h"

int (*numi_should_stop)(void) = NULL;

static int s_turns;

int numi_init(const uint8_t *model_blob) {
  s_turns = 0;
  /* The real engine parses the blob header; the stub only checks the magic. */
  return (model_blob && memcmp(model_blob, "NUMI", 4) == 0) ? 0 : -1;
}

void numi_reset(void) { s_turns = 0; }

/* ---- tiny calculator: + - * / ^ ( ) unary minus, floats ---- */
typedef struct {
  const char *p;
  int err;
} calc_t;

static void skip(calc_t *c) {
  while (*c->p == ' ') c->p++;
}
static float expr(calc_t *c);
static float atom(calc_t *c) {
  skip(c);
  if (*c->p == '(') {
    c->p++;
    float v = expr(c);
    skip(c);
    if (*c->p == ')') c->p++; else c->err = 1;
    return v;
  }
  if (*c->p == '-') { c->p++; return -atom(c); }
  if ((*c->p >= '0' && *c->p <= '9') || *c->p == '.') {
    float v = 0, scale = 0;
    while ((*c->p >= '0' && *c->p <= '9') || *c->p == '.') {
      if (*c->p == '.') { scale = 1; }
      else {
        v = v * 10 + (*c->p - '0');
        if (scale) scale *= 10;
      }
      c->p++;
    }
    return scale ? v / scale : v;
  }
  c->err = 1;
  return 0;
}
static float ipow(float b, float e) {
  int n = (int)e;
  if ((float)n != e || n < 0 || n > 64) { return 0; }
  float r = 1;
  while (n--) r *= b;
  return r;
}
static float power(calc_t *c) {
  float b = atom(c);
  skip(c);
  if (*c->p == '^') { c->p++; float e = power(c); return ipow(b, e); }
  return b;
}
static float term(calc_t *c) {
  float v = power(c);
  for (;;) {
    skip(c);
    if (*c->p == '*') { c->p++; v *= power(c); }
    else if (*c->p == '/') {
      c->p++;
      float d = power(c);
      if (d == 0) c->err = 1; else v /= d;
    } else return v;
  }
}
static float expr(calc_t *c) {
  float v = term(c);
  for (;;) {
    skip(c);
    if (*c->p == '+') { c->p++; v += term(c); }
    else if (*c->p == '-') { c->p++; v -= term(c); }
    else return v;
  }
}

static void fmt_float(float v, char *out, int outlen) {
  char buf[32];
  int i = 0;
  if (v < 0) { buf[i++] = '-'; v = -v; }
  if (v > 2e9f) { strncpy(out, "overflow", outlen); out[outlen - 1] = 0; return; }
  unsigned long ip = (unsigned long)v;
  unsigned long fp = (unsigned long)((v - (float)ip) * 10000.0f + 0.5f);
  if (fp >= 10000) { ip++; fp -= 10000; }
  char tmp[16];
  int n = 0;
  do { tmp[n++] = '0' + ip % 10; ip /= 10; } while (ip);
  while (n) buf[i++] = tmp[--n];
  if (fp) {
    buf[i++] = '.';
    char d[4];
    for (int k = 3; k >= 0; k--) { d[k] = '0' + fp % 10; fp /= 10; }
    int last = 3;
    while (last > 0 && d[last] == '0') last--;
    for (int k = 0; k <= last; k++) buf[i++] = d[k];
  }
  buf[i] = 0;
  strncpy(out, buf, outlen);
  out[outlen - 1] = 0;
}

void numi_calc(const char *e, char *out, int outlen) {
  calc_t c = {e, 0};
  float v = expr(&c);
  skip(&c);
  if (c.err || *c.p) { strncpy(out, "error", outlen); out[outlen - 1] = 0; return; }
  fmt_float(v, out, outlen);
}

/* ---- canned streaming replies ---- */
static int emit_words(const char *text, numi_text_cb cb, void *ctx) {
  char piece[48];
  int n = 0;
  const char *p = text;
  while (*p) {
    int len = 0;
    while (p[len] && p[len] != ' ' && len < (int)sizeof(piece) - 2) len++;
    if (p[len] == ' ') len++;
    memcpy(piece, p, len);
    piece[len] = 0;
    p += len;
    cb(piece, ctx);
    n++;
    eadk_timing_msleep(70); /* pretend each token takes time */
    if (numi_should_stop && numi_should_stop()) {
      cb(" [stopped]", ctx);
      break;
    }
  }
  return n;
}

static int is_math_char(char ch) {
  return (ch >= '0' && ch <= '9') || ch == '.' || ch == '+' || ch == '-' ||
         ch == '*' || ch == '/' || ch == '^' || ch == '(' || ch == ')' || ch == ' ';
}

int numi_reply(const char *user, numi_text_cb cb, void *ctx) {
  char reply[320];
  s_turns++;
  /* Find a contiguous arithmetic expression containing an operator. */
  const char *start = NULL;
  int best = 0;
  for (const char *p = user; *p; p++) {
    if (!is_math_char(*p) || *p == ' ') continue;
    int len = 0, ops = 0, digits = 0;
    while (is_math_char(p[len])) {
      char ch = p[len];
      if (ch >= '0' && ch <= '9') digits++;
      else if (ch != ' ' && ch != '.' && ch != '(' && ch != ')') ops++;
      len++;
    }
    if (ops && digits >= 2 && len > best) { best = len; start = p; }
    p += len - 1;
  }
  if (start) {
    char e[64], r[24];
    int n = best < 63 ? best : 63;
    memcpy(e, start, n);
    while (n && e[n - 1] == ' ') n--;
    e[n] = 0;
    numi_calc(e, r, sizeof(r));
    strcpy(reply, "Let me use the calculator. [");
    strcat(reply, e);
    strcat(reply, " = ");
    strcat(reply, r);
    strcat(reply, "] So the answer is ");
    strcat(reply, r);
    strcat(reply, ".");
  } else if (s_turns == 1) {
    strcpy(reply,
           "Hello! I am Numi, a tiny language model that lives in your "
           "calculator. (Stub engine: the real model is not linked yet.)");
  } else {
    strcpy(reply, "You said: \"");
    strncat(reply, user, 120);
    strcat(reply, "\". I am only a stub for now, but the real Numi will answer "
                  "here, word by word.");
  }
  return emit_words(reply, cb, ctx);
}
