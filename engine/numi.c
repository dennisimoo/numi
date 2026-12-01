/* Numi inference engine: Llama-style decoder, Q4_0 weights read in place from flash,
   int8 KV cache, greedy decoding with a calculator tool. Plain C99, no dependencies but libm. */
#include "numi.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int (*numi_should_stop)(void) = 0;

typedef struct {
  uint32_t vocab, dim, layers, heads, kvh, ffn, ctx;
  uint32_t sp_user, sp_bot, sp_end, sp_doc, sp_calc, sp_res, sp_resc;
  const uint32_t *offs; const float *scores; const uint16_t *sorted; const char *pieces;
  const uint8_t *tok;                    /* Q4 vocab x dim */
  const uint8_t *L;                      /* start of layer weights */
  uint32_t layer_bytes, q4_dd, q4_kd, q4_od, q4_fd, q4_df; /* byte sizes of matrices */
  const float *final_norm;
} Model;

static Model M;
static float *x, *xb, *xb2, *hb, *hb2, *q, *att, *rc, *rs;
static int8_t *kc, *vc;                  /* [layer][pos][kvdim] */
static float *ks, *vs;                   /* per (layer,pos,kvhead) scale */
static int pos;
static int hd, kvdim;

/* ---------- helpers ---------- */
static float f16(uint16_t h) {
  uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, out;
  if (e == 0) { if (m == 0) out = s << 31; else { e = 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; out = (s << 31) | ((e + 112) << 23) | (m << 13); } }
  else if (e == 31) out = (s << 31) | 0x7f800000 | (m << 13);
  else out = (s << 31) | ((e + 112) << 23) | (m << 13);
  float f; memcpy(&f, &out, 4); return f;
}
static uint32_t q4size(uint32_t n) { return n / 32 * 18; }

/* out[r] = W[r,:] . v  for Q4 matrix with `rows` rows of length n */
static void matvec(float *out, const uint8_t *W, const float *v, int rows, int n) {
  int nb = n / 32;
  for (int r = 0; r < rows; r++) {
    const uint8_t *b = W + (uint32_t)r * nb * 18;
    float acc = 0.f;
    for (int k = 0; k < nb; k++, b += 18) {
      float d = f16((uint16_t)(b[0] | (b[1] << 8)));
      const uint8_t *qq = b + 2; const float *vv = v + k * 32; float s = 0.f;
      for (int j = 0; j < 16; j++) {
        s += (float)((int)(qq[j] & 15) - 8) * vv[2 * j] + (float)((int)(qq[j] >> 4) - 8) * vv[2 * j + 1];
      }
      acc += d * s;
    }
    out[r] = acc;
  }
}
static float rowdot(const uint8_t *W, int r, const float *v, int n) { float o; matvec(&o, W + (uint32_t)r * (n / 32) * 18, v, 1, n); return o; }
static void rowget(float *out, const uint8_t *W, int r, int n) {
  const uint8_t *b = W + (uint32_t)r * (n / 32) * 18;
  for (int k = 0; k < n / 32; k++, b += 18) {
    float d = f16((uint16_t)(b[0] | (b[1] << 8)));
    for (int j = 0; j < 16; j++) { out[k*32+2*j] = d * ((int)(b[2+j] & 15) - 8); out[k*32+2*j+1] = d * ((int)(b[2+j] >> 4) - 8); }
  }
}
static void rmsnorm(float *o, const float *in, const float *w, int n) {
  float ss = 0.f; for (int i = 0; i < n; i++) ss += in[i] * in[i];
  ss = 1.0f / sqrtf(ss / n + 1e-5f);
  for (int i = 0; i < n; i++) o[i] = in[i] * ss * w[i];
}

/* ---------- init ---------- */
int numi_init(const uint8_t *blob) {
  if (memcmp(blob, "NUMI", 4) != 0) return -1;
  const uint32_t *h = (const uint32_t *)(blob + 4);
  if (h[0] != 1) return -2;
  M.vocab = h[1]; M.dim = h[2]; M.layers = h[3]; M.heads = h[4]; M.kvh = h[5]; M.ffn = h[6]; M.ctx = h[7];
  const uint32_t *s = h + 8;
  M.sp_user = s[0]; M.sp_bot = s[1]; M.sp_end = s[2]; M.sp_doc = s[3]; M.sp_calc = s[4]; M.sp_res = s[5]; M.sp_resc = s[6];
  const uint8_t *p = (const uint8_t *)(s + 7);
  M.offs = (const uint32_t *)p; p += 4 * (M.vocab + 1);
  M.scores = (const float *)p; p += 4 * M.vocab;
  M.sorted = (const uint16_t *)p; p += 2 * M.vocab; while ((p - blob) % 4) p++;
  M.pieces = (const char *)p; p += M.offs[M.vocab]; while ((p - blob) % 4) p++;
  hd = M.dim / M.heads; kvdim = M.kvh * hd;
  M.tok = p; p += q4size(M.vocab * M.dim);
  M.q4_dd = q4size(M.dim * M.dim); M.q4_kd = q4size(kvdim * M.dim); M.q4_fd = q4size(M.ffn * M.dim); M.q4_df = q4size(M.dim * M.ffn);
  M.layer_bytes = 4 * M.dim * 2 + M.q4_dd * 2 + M.q4_kd * 2 + M.q4_fd * 2 + M.q4_df;
  M.L = p; p += M.layer_bytes * M.layers;
  M.final_norm = (const float *)p;
  int D = M.dim, F = M.ffn, C = M.ctx;
  x = malloc(4 * D); xb = malloc(4 * D); xb2 = malloc(4 * D); q = malloc(4 * D);
  hb = malloc(4 * F); hb2 = malloc(4 * F); att = malloc(4 * C); rc = malloc(4 * hd / 2); rs = malloc(4 * hd / 2);
  kc = malloc((size_t)M.layers * C * kvdim); vc = malloc((size_t)M.layers * C * kvdim);
  ks = malloc(4 * (size_t)M.layers * C * M.kvh); vs = malloc(4 * (size_t)M.layers * C * M.kvh);
  if (!x || !xb || !xb2 || !q || !hb || !hb2 || !att || !rc || !rs || !kc || !vc || !ks || !vs) return -3;
  pos = 0;
  return 0;
}
void numi_reset(void) { pos = 0; }

/* ---------- forward one token at `pos` (no logits; caller asks for them) ---------- */
static void forward(int token) {
  int D = M.dim, F = M.ffn, C = M.ctx;
  rowget(x, M.tok, token, D);
  for (int i = 0; i < hd / 2; i++) {
    float fr = powf(10000.0f, -2.0f * i / hd) * pos;
    rc[i] = cosf(fr); rs[i] = sinf(fr);
  }
  for (uint32_t l = 0; l < M.layers; l++) {
    const uint8_t *w = M.L + l * M.layer_bytes;
    const float *an = (const float *)w; w += 4 * D;
    const uint8_t *wq = w; w += M.q4_dd; const uint8_t *wk = w; w += M.q4_kd;
    const uint8_t *wv = w; w += M.q4_kd; const uint8_t *wo = w; w += M.q4_dd;
    const float *fn = (const float *)w; w += 4 * D;
    const uint8_t *w1 = w; w += M.q4_fd; const uint8_t *w3 = w; w += M.q4_fd; const uint8_t *w2 = w;
    rmsnorm(xb, x, an, D);
    matvec(q, wq, xb, D, D);
    matvec(xb2, wk, xb, kvdim, D);       /* k into xb2[0:kvdim] */
    matvec(hb, wv, xb, kvdim, D);        /* v into hb[0:kvdim] (hb free here) */
    for (int hh = 0; hh < (int)M.heads; hh++) {
      float *qh = q + hh * hd;
      for (int i = 0; i < hd / 2; i++) { float a = qh[2*i], b = qh[2*i+1]; qh[2*i] = a*rc[i] - b*rs[i]; qh[2*i+1] = a*rs[i] + b*rc[i]; }
    }
    for (int g = 0; g < (int)M.kvh; g++) {
      float *kh = xb2 + g * hd;
      for (int i = 0; i < hd / 2; i++) { float a = kh[2*i], b = kh[2*i+1]; kh[2*i] = a*rc[i] - b*rs[i]; kh[2*i+1] = a*rs[i] + b*rc[i]; }
      /* quantize k,v head to int8 with one scale each */
      float mk = 1e-12f, mv = 1e-12f;
      for (int i = 0; i < hd; i++) { float ak = fabsf(kh[i]), av = fabsf(hb[g*hd+i]); if (ak > mk) mk = ak; if (av > mv) mv = av; }
      size_t base = ((size_t)l * C + pos) * kvdim + g * hd;
      size_t si = ((size_t)l * C + pos) * M.kvh + g;
      ks[si] = mk / 127.f; vs[si] = mv / 127.f;
      for (int i = 0; i < hd; i++) { kc[base+i] = (int8_t)lrintf(kh[i] / ks[si]); vc[base+i] = (int8_t)lrintf(hb[g*hd+i] / vs[si]); }
    }
    float sc = 1.0f / sqrtf((float)hd);
    int rep = M.heads / M.kvh;
    for (int hh = 0; hh < (int)M.heads; hh++) {
      int g = hh / rep; float *qh = q + hh * hd; float mx = -1e30f;
      for (int t = 0; t <= pos; t++) {
        const int8_t *kt = kc + ((size_t)l * C + t) * kvdim + g * hd; float dsum = 0.f;
        for (int i = 0; i < hd; i++) dsum += qh[i] * kt[i];
        att[t] = dsum * ks[((size_t)l * C + t) * M.kvh + g] * sc; if (att[t] > mx) mx = att[t];
      }
      float sum = 0.f; for (int t = 0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
      float *o = xb + hh * hd; for (int i = 0; i < hd; i++) o[i] = 0.f;
      for (int t = 0; t <= pos; t++) {
        const int8_t *vt = vc + ((size_t)l * C + t) * kvdim + g * hd;
        float a = att[t] / sum * vs[((size_t)l * C + t) * M.kvh + g];
        for (int i = 0; i < hd; i++) o[i] += a * vt[i];
      }
    }
    matvec(xb2, wo, xb, D, D);
    for (int i = 0; i < D; i++) x[i] += xb2[i];
    rmsnorm(xb, x, fn, D);
    matvec(hb, w1, xb, F, D); matvec(hb2, w3, xb, F, D);
    for (int i = 0; i < F; i++) { float g = hb[i]; hb[i] = g / (1.f + expf(-g)) * hb2[i]; }
    matvec(xb2, w2, hb, D, F);
    for (int i = 0; i < D; i++) x[i] += xb2[i];
  }
  rmsnorm(x, x, M.final_norm, D);
  pos++;
}

/* ---------- tokenizer (sentencepiece BPE, byte fallback, '▁' for spaces) ---------- */
static int piece_len(int id) { return M.offs[id + 1] - M.offs[id]; }
static const char *piece(int id) { return M.pieces + M.offs[id]; }
static int lookup(const char *s, int n) {
  int lo = 0, hi = M.vocab - 1;
  while (lo <= hi) {
    int mid = (lo + hi) / 2, id = M.sorted[mid], pl = piece_len(id);
    int c = memcmp(piece(id), s, pl < n ? pl : n); if (c == 0) c = pl - n;
    if (c == 0) return id; if (c < 0) lo = mid + 1; else hi = mid - 1;
  }
  return -1;
}
static int byte_piece(unsigned char b) {
  static const char hx[] = "0123456789ABCDEF"; char s[6] = {'<', '0', 'x', hx[b >> 4], hx[b & 15], '>'};
  return lookup(s, 6);
}
/* encode text into toks (max cap); returns count */
static int encode(const char *text, int *toks, int cap) {
  static char buf[512]; int n = 0, bl = 0;
  for (const char *c = text; *c && bl < 500; c++) {
    if (*c == ' ') { buf[bl++] = (char)0xE2; buf[bl++] = (char)0x96; buf[bl++] = (char)0x81; } else buf[bl++] = *c;
  }
  /* initial: one token per UTF-8 char, byte fallback otherwise */
  static int start[512]; static int lens[512];
  for (int i = 0; i < bl && n < cap;) {
    unsigned char ch = (unsigned char)buf[i]; int cl = ch < 0x80 ? 1 : ch < 0xE0 ? 2 : ch < 0xF0 ? 3 : 4;
    if (i + cl > bl) cl = 1;
    int id = lookup(buf + i, cl);
    if (id >= 0) { toks[n] = id; start[n] = i; lens[n] = cl; n++; }
    else for (int k = 0; k < cl && n < cap; k++) { toks[n] = byte_piece((unsigned char)buf[i + k]); start[n] = -1; lens[n] = 0; n++; }
    i += cl;
  }
  /* greedy merges by best score */
  for (;;) {
    float best = -1e30f; int bi = -1, bid = -1;
    for (int i = 0; i + 1 < n; i++) {
      if (start[i] < 0 || start[i + 1] < 0) continue;
      int id = lookup(buf + start[i], lens[i] + lens[i + 1]);
      if (id >= 0 && M.scores[id] > best) { best = M.scores[id]; bi = i; bid = id; }
    }
    if (bi < 0) break;
    toks[bi] = bid; lens[bi] += lens[bi + 1];
    for (int i = bi + 1; i + 1 < n; i++) { toks[i] = toks[i + 1]; start[i] = start[i + 1]; lens[i] = lens[i + 1]; }
    n--;
  }
  return n;
}
/* decode one token to text (writes into out, returns length) */
static int decode(int id, char *out) {
  const char *p = piece(id); int pl = piece_len(id), o = 0;
  if (pl == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
    int v = 0; for (int k = 3; k < 5; k++) { char c = p[k]; v = v * 16 + (c <= '9' ? c - '0' : c - 'A' + 10); }
    out[0] = (char)v; out[1] = 0; return 1;
  }
  for (int i = 0; i < pl; i++) {
    const unsigned char *u = (const unsigned char *)p + i;
    if (i + 2 < pl && u[0] == 0xE2 && u[1] == 0x96 && u[2] == 0x81) { out[o++] = ' '; i += 2; }
    else if (i + 2 < pl && u[0] == 0xE2 && u[1] == 0x80) {   /* typographic punctuation -> ASCII (calculator font) */
      unsigned char c = u[2];
      if (c == 0x94 || c == 0x93) { out[o++] = ' '; out[o++] = '-'; out[o++] = ' '; }
      else if (c == 0x98 || c == 0x99) out[o++] = '\'';
      else if (c == 0x9C || c == 0x9D) out[o++] = '"';
      else if (c == 0xA6) { out[o++] = '.'; out[o++] = '.'; out[o++] = '.'; }
      else out[o++] = ' ';
      i += 2;
    }
    else if (u[0] == 0xC2 && i + 1 < pl && u[1] == 0xB2) { out[o++] = '^'; out[o++] = '2'; i += 1; }
    else out[o++] = p[i];
  }
  out[o] = 0; return o;
}

/* ---------- calculator tool (mirrors gen/calc.py) ---------- */
static const char *E; static int Eerr;
static double c_expr(void);
static void skip(void) { while (*E == ' ') E++; }
static double c_atom(void) {
  skip();
  if ((*E >= '0' && *E <= '9') || *E == '.') { char *end; double v = strtod(E, &end); if (end == E) { Eerr = 1; return 0; } E = end; return v; }
  if (*E == '(') { E++; double v = c_expr(); skip(); if (*E != ')') { Eerr = 1; return 0; } E++; return v; }
  if (*E >= 'a' && *E <= 'z') {
    char nm[8]; int k = 0; while (*E >= 'a' && *E <= 'z' && k < 7) nm[k++] = *E++; nm[k] = 0;
    if (!strcmp(nm, "pi")) return 3.14159265358979323846;
    if (!strcmp(nm, "e")) return 2.71828182845904523536;
    skip(); if (*E != '(') { Eerr = 1; return 0; } E++;
    double v = c_expr(); skip(); if (*E != ')') { Eerr = 1; return 0; } E++;
    const double R = 3.14159265358979323846 / 180.0;
    if (!strcmp(nm, "sqrt")) { if (v < 0) Eerr = 1; return sqrt(v); }
    if (!strcmp(nm, "abs")) return fabs(v);
    if (!strcmp(nm, "floor")) return floor(v);
    if (!strcmp(nm, "ceil")) return ceil(v);
    if (!strcmp(nm, "round")) return floor(v + 0.5);
    if (!strcmp(nm, "ln")) { if (v <= 0) Eerr = 1; return log(v); }
    if (!strcmp(nm, "log")) { if (v <= 0) Eerr = 1; return log10(v); }
    if (!strcmp(nm, "sin")) return sin(v * R);
    if (!strcmp(nm, "cos")) return cos(v * R);
    if (!strcmp(nm, "tan")) return tan(v * R);
    if (!strcmp(nm, "asin")) { if (v < -1 || v > 1) Eerr = 1; return asin(v) / R; }
    if (!strcmp(nm, "acos")) { if (v < -1 || v > 1) Eerr = 1; return acos(v) / R; }
    if (!strcmp(nm, "atan")) return atan(v) / R;
    Eerr = 1; return 0;
  }
  Eerr = 1; return 0;
}
static double c_unary(void);
static double c_power(void) {
  double b = c_atom(); skip();
  if (*E == '^') { E++; double ex = c_unary(); double r = pow(b, ex); if (b < 0 && ex != floor(ex)) Eerr = 1; return r; }
  return b;
}
static double c_unary(void) { skip(); if (*E == '-') { E++; return -c_unary(); } return c_power(); }
static double c_term(void) {
  double v = c_unary();
  for (;;) { skip(); if (*E == '*') { E++; v *= c_unary(); } else if (*E == '/') { E++; double r = c_unary(); if (r == 0) Eerr = 1; else v /= r; } else return v; }
}
static double c_expr(void) {
  double v = c_term();
  for (;;) { skip(); if (*E == '+') { E++; v += c_term(); } else if (*E == '-') { E++; v -= c_term(); } else return v; }
}
static int strip_zeros(char *s) { int n = strlen(s); if (strchr(s, '.')) { while (n > 0 && s[n-1] == '0') s[--n] = 0; if (n > 0 && s[n-1] == '.') s[--n] = 0; } return n; }
static void put_fixed(char *out, double v, int dec) {   /* v >= 0 */
  double sc = 1; for (int i = 0; i < dec; i++) sc *= 10;
  /* round the exact binary value (like printf/Python): product residual via fma, ties to even */
  double tp = v * sc, err = fma(v, sc, -tp), fl = floor(tp), fr = tp - fl;
  long long t = (long long)fl;
  if (fr > 0.5 || (fr == 0.5 && (err > 0 || (err == 0 && (t & 1))))) t++;
  else if (fr == 0.5 && err < 0) { /* true value just below .5: keep */ }
  long long ip = t / (long long)sc, fp = t % (long long)sc;
  char tmp[32]; int k = 0; if (ip == 0) tmp[k++] = '0'; while (ip > 0) { tmp[k++] = '0' + ip % 10; ip /= 10; }
  int o = 0; while (k > 0) out[o++] = tmp[--k];
  if (dec > 0) { out[o++] = '.'; for (int i = dec - 1; i >= 0; i--) { long long p = 1; for (int j = 0; j < i; j++) p *= 10; out[o++] = '0' + (fp / p) % 10; } }
  out[o] = 0; strip_zeros(out);
}
static void fmt(double v, char *out) {
  if (fabs(v) < 1e-12) { strcpy(out, "0"); return; }
  if (fabs(v - llround(v)) < 1e-9 * (fabs(v) > 1 ? fabs(v) : 1) && fabs(v) < 1e12) {
    long long iv = llround(v); char tmp[24]; int k = 0, o = 0; long long a = iv < 0 ? -iv : iv;
    if (a == 0) tmp[k++] = '0'; while (a > 0) { tmp[k++] = '0' + a % 10; a /= 10; }
    if (iv < 0) out[o++] = '-'; while (k > 0) out[o++] = tmp[--k]; out[o] = 0; return;
  }
  int neg = v < 0; double a = fabs(v); int e = (int)floor(log10(a));
  double m = a / pow(10, e); if (llround(m * 1e5) >= 1000000) { e++; m = a / pow(10, e); }
  char *o = out; if (neg) *o++ = '-';
  if (e < -4 || e >= 6) { put_fixed(o, m, 5); o += strlen(o); *o++ = '*'; *o++ = '1'; *o++ = '0'; *o++ = '^';
    int ee = e; if (ee < 0) { *o++ = '-'; ee = -ee; } char t[8]; int k = 0; do { t[k++] = '0' + ee % 10; ee /= 10; } while (ee); while (k) *o++ = t[--k]; *o = 0; return; }
  put_fixed(o, a, 5 - e);
}
void numi_calc(const char *expr, char *out, int outlen) {
  (void)outlen; E = expr; Eerr = 0; double v = c_expr(); skip();
  if (Eerr || *E || v != v || v > 1e300 || v < -1e300) { strcpy(out, "error"); return; }
  fmt(v, out);
}

/* ---------- generation ---------- */
static int is_digit_piece(int id) { const char *p = piece(id); int n = piece_len(id); return n == 1 && p[0] >= '0' && p[0] <= '9'; }
#define MAXGEN 140
int numi_reply(const char *user, numi_text_cb on_text, void *ctx) {
  static int toks[200]; static int gen[MAXGEN]; int ng = 0; char txt[64];
  int n = encode(user, toks + 1, 120);
  if (pos + n + 2 + 90 > (int)M.ctx) pos = 0;           /* not enough room: start a fresh conversation */
  toks[0] = M.sp_user; toks[n + 1] = M.sp_bot; n += 2;
  for (int i = 0; i < n; i++) forward(toks[i]);
  static char expr[96]; int in_calc = 0, el = 0;
  while (ng < MAXGEN && pos < (int)M.ctx) {
    if (numi_should_stop && numi_should_stop()) break;
    /* streamed argmax over the vocabulary with a mild repetition penalty (no logits buffer) */
    int best = 0; float bv = -1e30f;
    for (uint32_t t = 0; t < M.vocab; t++) {
      if (t == M.sp_resc || t == M.sp_user || t == M.sp_bot || t == M.sp_doc) continue;
      float l = rowdot(M.tok, t, x, M.dim);
      if (t > M.sp_resc && !is_digit_piece(t)) for (int j = 0; j < ng; j++) if (gen[j] == (int)t) { l = l > 0 ? l / 1.15f : l * 1.15f; break; }
      if (l > bv) { bv = l; best = t; }
    }
    if (best == (int)M.sp_end) break;
    /* guard: a tiny model can loop on digits; stop a number after 14 digits outside a calc */
    if (!in_calc && is_digit_piece(best)) { int run = 0; for (int j = ng - 1; j >= 0 && is_digit_piece(gen[j]); j--) run++; if (run >= 14) break; }
    gen[ng++] = best;
    if (best == (int)M.sp_calc) { in_calc = 1; el = 0; forward(best); continue; }
    if (best == (int)M.sp_res) {
      forward(best);
      expr[el] = 0; char res[48]; numi_calc(expr, res, sizeof res);
      if (on_text) { on_text(" [", ctx); on_text(expr, ctx); on_text(" = ", ctx); on_text(res, ctx); on_text("] ", ctx); }
      int rt[48]; int rn = encode(res, rt, 40);
      for (int i = 0; i < rn && pos < (int)M.ctx; i++) forward(rt[i]);
      if (pos < (int)M.ctx) forward(M.sp_resc);
      in_calc = 0; continue;
    }
    int l = decode(best, txt);
    if (in_calc) { for (int i = 0; i < l && el < 95; i++) expr[el++] = txt[i]; }
    else if (on_text) on_text(txt, ctx);
    forward(best);
  }
  if (pos < (int)M.ctx) forward(M.sp_end);
  return ng;
}

/* debug hook for host tests: tokenize text */
int numi_debug_encode(const char *text, int *toks, int cap) { return encode(text, toks, cap); }
