/* Numi chat UI for the NumWorks calculator (EADK external app).
 *
 * Screen layout (320x240, small font = 7x14 px glyphs, 45 columns):
 *   y   0..17   title bar: "Numi" + input mode indicator
 *   y  19..200  transcript: 13 word-wrapped lines (user = blue, Numi = black)
 *   y 203..221  input line
 *   y 224..239  help line
 *
 * Keypad input (own state machine on raw eadk_keyboard_scan(), NumWorks-like):
 *   default "123" layer : digits, + - * / ^ ( ) . , and function keys
 *                         (sin -> "sin(", sqrt -> "sqrt(", x^2 -> "^2" ...)
 *                         ans = space, x10^x = "E"
 *   alpha               : next key types its printed letter (one-shot)
 *   alpha, alpha        : alpha lock (stays on letters until alpha again)
 *   shift, alpha        : uppercase letter (one-shot); then alpha = CAPS lock
 *   shift + key         : shifted symbol ( [ ] { } _ = < > ) on 123 layer
 *   alpha+minus = space, alpha+0 = ?, alpha+. = !, alpha+xnt/var/toolbox = : ; "
 *   EXE / OK            : send          Backspace : delete (shift: clear line)
 *   Up / Down           : scroll        (shift: page)
 *   Toolbox             : help screen   Var : new chat
 *   Back                : stop reply while streaming, otherwise exit
 *   Home                : exit
 *
 * RAM: ~3.6 KB of static UI state; no framebuffer (text drawn with
 * eadk_display_draw_string, rows cleared with push_rect_uniform). */
#include <eadk.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "numi.h"

#if !PLATFORM_DEVICE
#include <stdlib.h>
#include "sim_shot.h"
#endif

#if PLATFORM_DEVICE
#define SECTION(s) __attribute__((section(s)))
#else
#define SECTION(s)
#endif

const char eadk_app_name[] SECTION(".rodata.eadk_app_name") = "Numi";
const uint32_t eadk_api_level SECTION(".rodata.eadk_api_level") = 0;

extern const uint8_t numi_model[];

/* ------------------------------------------------------------------ layout */
#define CW 7
#define CH 14
#define COLS 45
#define MARGIN_X 2
#define TITLE_H 18
#define TRANS_Y 19
#define ROWS 13
#define INPUT_Y 203
#define INPUT_H 19
#define HELP_Y 224
#define MAXL 64       /* transcript lines kept (ring buffer) */
#define INPUT_MAX 160 /* max user message length */

#define RGB(r, g, b) \
  ((eadk_color_t)((((r) >> 3) << 11) | (((g) >> 2) << 5) | ((b) >> 3)))
#define C_BG RGB(255, 255, 255)
#define C_TITLE_BG RGB(255, 183, 52) /* NumWorks yellow */
#define C_TITLE_FG RGB(0, 0, 0)
#define C_MODE_BG RGB(60, 60, 60)
#define C_MODE_FG RGB(255, 255, 255)
#define C_USER RGB(25, 90, 200)
#define C_NUMI RGB(20, 20, 20)
#define C_SYS RGB(130, 130, 130)
#define C_INPUT_BG RGB(238, 238, 238)
#define C_INPUT_FG RGB(0, 0, 0)
#define C_HELP RGB(110, 110, 110)
#define C_RULE RGB(200, 200, 200)

enum { ROLE_SYS = 0, ROLE_USER = 1, ROLE_NUMI = 2 };

typedef struct {
  uint8_t role;
  uint8_t len;
  uint8_t cont; /* continuation of a wrapped message */
  char t[COLS + 1];
} line_t;

static line_t g_lines[MAXL];
static uint32_t g_nlines;  /* total lines ever created (ring index = n % MAXL) */
static int g_scroll;       /* lines scrolled up from the bottom */
static bool g_full_dirty;  /* transcript needs a full redraw */
static bool g_last_dirty;  /* only the last line changed */

static char g_input[INPUT_MAX + 1];
static int g_ilen;

/* modifier state */
static bool g_shift;     /* one-shot shift */
static uint8_t g_alpha;  /* 0 = off, 1 = one-shot, 2 = lock */
static bool g_caps;      /* uppercase letters while alpha is on */

static bool g_streaming;
static bool g_quit;
static bool g_demo; /* simulator scripted demo: never touch the keyboard */
static eadk_keyboard_state_t g_prev_keys;

/* ------------------------------------------------------------- drawing */
static void fill(int x, int y, int w, int h, eadk_color_t c) {
  if (w <= 0 || h <= 0) return;
  eadk_display_push_rect_uniform((eadk_rect_t){x, y, w, h}, c);
}

static void text(const char *s, int x, int y, eadk_color_t fg, eadk_color_t bg) {
  eadk_display_draw_string(s, (eadk_point_t){x, y}, false, fg, bg);
}

static const char *mode_label(void) {
  if (g_alpha == 2) return g_caps ? "ABC" : "abc";
  if (g_alpha == 1) return g_caps ? "A" : "a";
  if (g_shift) return "shift";
  return "123";
}

static void draw_title(void) {
  fill(0, 0, EADK_SCREEN_WIDTH, TITLE_H, C_TITLE_BG);
  text("Numi", MARGIN_X + 2, 2, C_TITLE_FG, C_TITLE_BG);
  if (g_streaming) text("replying...", 60, 2, C_TITLE_FG, C_TITLE_BG);
  if (g_scroll > 0) text("[scrolled]", 150, 2, C_TITLE_FG, C_TITLE_BG);
  const char *m = mode_label();
  int w = (int)strlen(m) * CW + 8;
  int x = EADK_SCREEN_WIDTH - w - 3;
  fill(x, 2, w, CH, C_MODE_BG);
  text(m, x + 4, 2, C_MODE_FG, C_MODE_BG);
}

static eadk_color_t role_color(int role) {
  return role == ROLE_USER ? C_USER : role == ROLE_NUMI ? C_NUMI : C_SYS;
}

static int max_scroll(void) {
  int avail = g_nlines < MAXL ? (int)g_nlines : MAXL;
  return avail > ROWS ? avail - ROWS : 0;
}

static void draw_row(int r, const line_t *l) {
  int y = TRANS_Y + r * CH;
  if (!l) {
    fill(0, y, EADK_SCREEN_WIDTH, CH, C_BG);
    return;
  }
  fill(0, y, MARGIN_X, CH, C_BG);
  text(l->t, MARGIN_X, y, role_color(l->role), C_BG);
  int x = MARGIN_X + l->len * CW;
  fill(x, y, EADK_SCREEN_WIDTH - x, CH, C_BG);
}

static void draw_transcript(bool only_last) {
  int total = (int)g_nlines;
  int top = (total > ROWS ? total - ROWS : 0) - g_scroll;
  if (top < 0) top = 0;
  for (int r = 0; r < ROWS; r++) {
    int i = top + r;
    if (only_last && i != total - 1) continue;
    draw_row(r, i < total ? &g_lines[i % MAXL] : NULL);
  }
}

static void draw_input(void) {
  fill(0, INPUT_Y - 2, EADK_SCREEN_WIDTH, 1, C_RULE);
  fill(0, INPUT_Y - 1, EADK_SCREEN_WIDTH, 1, C_BG);
  fill(0, INPUT_Y, EADK_SCREEN_WIDTH, INPUT_H, C_INPUT_BG);
  int ty = INPUT_Y + (INPUT_H - CH) / 2;
  if (g_streaming) {
    text("Numi is replying...  Back = stop", MARGIN_X, ty, C_SYS, C_INPUT_BG);
    return;
  }
  char buf[COLS + 1];
  int avail = COLS - 3; /* "> " prompt + cursor */
  int start = g_ilen > avail ? g_ilen - avail : 0;
  int n = g_ilen - start;
  buf[0] = start ? '<' : '>';
  buf[1] = ' ';
  memcpy(buf + 2, g_input + start, n);
  buf[2 + n] = '_';
  buf[3 + n] = 0;
  text(buf, MARGIN_X, ty, C_INPUT_FG, C_INPUT_BG);
}

static void draw_help(void) {
  fill(0, HELP_Y - 2, EADK_SCREEN_WIDTH, EADK_SCREEN_HEIGHT - HELP_Y + 2, C_BG);
  text("alpha=abc 2x=lock shift=ABC ans=spc EXE=send", MARGIN_X, HELP_Y + 1,
       C_HELP, C_BG);
}

static void redraw_all(void) {
  draw_title();
  fill(0, TITLE_H, EADK_SCREEN_WIDTH, 1, C_BG);
  draw_transcript(false);
  draw_input();
  draw_help();
  g_full_dirty = g_last_dirty = false;
}

static void flush_transcript(void) {
  if (g_full_dirty) draw_transcript(false);
  else if (g_last_dirty && g_scroll == 0) draw_transcript(true);
  g_full_dirty = g_last_dirty = false;
}

/* ---------------------------------------------------------- transcript */
static line_t *cur_line(void) { return &g_lines[(g_nlines - 1) % MAXL]; }

static void new_line(int role, bool cont) {
  line_t *l = &g_lines[g_nlines % MAXL];
  g_nlines++;
  l->role = role;
  l->cont = cont;
  l->len = 0;
  if (role == ROLE_USER) {
    l->t[0] = cont ? ' ' : '>';
    l->t[1] = ' ';
    l->len = 2;
  }
  l->t[l->len] = 0;
  g_scroll = 0; /* new output: jump back to the bottom */
  g_full_dirty = true;
}

static int indent_of(int role) { return role == ROLE_USER ? 2 : 0; }

static void append_char(int role, char c) {
  if (g_nlines == 0) new_line(role, false);
  if (c == '\n') { new_line(role, true); return; }
  if ((unsigned char)c < 32 || (unsigned char)c > 126) c = '?';
  line_t *l = cur_line();
  int ind = indent_of(role);
  if (l->len >= COLS) {
    if (c == ' ') { new_line(role, true); return; } /* drop space at a wrap */
    int sp = -1;
    for (int i = l->len - 1; i > ind; i--) {
      if (l->t[i] == ' ') { sp = i; break; }
    }
    char carry[COLS];
    int nc = 0;
    if (sp > 0) { /* move the partial word to the next line */
      nc = l->len - sp - 1;
      memcpy(carry, l->t + sp + 1, nc);
      l->len = sp;
      l->t[sp] = 0;
    }
    new_line(role, true);
    l = cur_line();
    memcpy(l->t + l->len, carry, nc);
    l->len += nc;
    l->t[l->len] = 0;
  }
  if (c == ' ' && l->cont && l->len == ind) return;
  l->t[l->len++] = c;
  l->t[l->len] = 0;
  g_last_dirty = true;
}

static void append_text(int role, const char *s) {
  while (*s) append_char(role, *s++);
}

static void add_message(int role, const char *s) {
  new_line(role, false);
  append_text(role, s);
}

/* ------------------------------------------------------------- keymap */
/* Letters / symbols on the alpha layer, indexed by eadk_key_t (0 = none). */
static char alpha_char(int k) {
  if (k >= eadk_key_exp && k <= eadk_key_square) return 'a' + (k - eadk_key_exp);
  if (k >= eadk_key_seven && k <= eadk_key_right_parenthesis)
    return 'm' + (k - eadk_key_seven);
  if (k >= eadk_key_four && k <= eadk_key_division) return 'r' + (k - eadk_key_four);
  if (k >= eadk_key_one && k <= eadk_key_plus) return 'w' + (k - eadk_key_one);
  switch (k) {
    case eadk_key_minus: return ' ';
    case eadk_key_zero: return '?';
    case eadk_key_dot: return '!';
    case eadk_key_xnt: return ':';
    case eadk_key_var: return ';';
    case eadk_key_toolbox: return '"';
  }
  return 0;
}

static const char *base_text(int k) {
  switch (k) {
    case eadk_key_xnt: return "x";
    case eadk_key_exp: return "e^";
    case eadk_key_ln: return "ln(";
    case eadk_key_log: return "log(";
    case eadk_key_imaginary: return "i";
    case eadk_key_comma: return ",";
    case eadk_key_power: return "^";
    case eadk_key_sine: return "sin(";
    case eadk_key_cosine: return "cos(";
    case eadk_key_tangent: return "tan(";
    case eadk_key_pi: return "pi";
    case eadk_key_sqrt: return "sqrt(";
    case eadk_key_square: return "^2";
    case eadk_key_seven: return "7";
    case eadk_key_eight: return "8";
    case eadk_key_nine: return "9";
    case eadk_key_left_parenthesis: return "(";
    case eadk_key_right_parenthesis: return ")";
    case eadk_key_four: return "4";
    case eadk_key_five: return "5";
    case eadk_key_six: return "6";
    case eadk_key_multiplication: return "*";
    case eadk_key_division: return "/";
    case eadk_key_one: return "1";
    case eadk_key_two: return "2";
    case eadk_key_three: return "3";
    case eadk_key_plus: return "+";
    case eadk_key_minus: return "-";
    case eadk_key_zero: return "0";
    case eadk_key_dot: return ".";
    case eadk_key_ee: return "E";
    case eadk_key_ans: return " ";
  }
  return NULL;
}

static const char *shift_text(int k) {
  switch (k) {
    case eadk_key_exp: return "[";
    case eadk_key_ln: return "]";
    case eadk_key_log: return "{";
    case eadk_key_imaginary: return "}";
    case eadk_key_comma: return "_";
    case eadk_key_sine: return "asin(";
    case eadk_key_cosine: return "acos(";
    case eadk_key_tangent: return "atan(";
    case eadk_key_pi: return "=";
    case eadk_key_sqrt: return "<";
    case eadk_key_square: return ">";
    case eadk_key_division: return "%";
  }
  return NULL;
}

/* ------------------------------------------------------------ actions */
static void input_insert(const char *s) {
  while (*s && g_ilen < INPUT_MAX) g_input[g_ilen++] = *s++;
  g_input[g_ilen] = 0;
}

static int ui_should_stop(void);

static void on_text(const char *piece, void *ctx) {
  (void)ctx;
  append_text(ROLE_NUMI, piece);
  flush_transcript();
}

static void new_chat(void) {
  numi_reset();
  g_nlines = 0;
  g_scroll = 0;
  add_message(ROLE_SYS, "New chat. Toolbox = help.");
  redraw_all();
}

static void send_message(void) {
  if (g_ilen == 0) return;
  char msg[INPUT_MAX + 1];
  memcpy(msg, g_input, g_ilen + 1);
  g_ilen = 0;
  g_input[0] = 0;
  add_message(ROLE_USER, msg);
  new_line(ROLE_NUMI, false);
  g_streaming = true;
  draw_title();
  flush_transcript();
  draw_input();
  int rc = numi_reply(msg, on_text, NULL);
  if (rc < 0) add_message(ROLE_SYS, "[engine error]");
  g_streaming = false;
  draw_title();
  flush_transcript();
  draw_input();
}

static void show_help_screen(void) {
  static const char *const lines[] = {
      "Numi keypad help",
      "",
      "123 layer: digits + - * / ^ ( ) . ,",
      "  sin cos tan ln log sqrt x^2 pi -> text",
      "  ans = space    x10^x = E",
      "alpha: next key = its letter (a..z)",
      "alpha alpha: letter lock (alpha = off)",
      "shift alpha: capital letter, again = CAPS",
      "alpha+  -  = space   0 = ?   . = !",
      "shift+ ( [ ] { } _ = < > ) on exp..x^2, shift+/ = %",
      "EXE/OK send   Backspace delete",
      "shift+Backspace clear line",
      "Up/Down scroll (shift: page)",
      "Var new chat  Back stop/exit  Home exit",
      "",
      "Press any key to return.",
  };
  fill(0, 0, EADK_SCREEN_WIDTH, EADK_SCREEN_HEIGHT, C_BG);
  fill(0, 0, EADK_SCREEN_WIDTH, TITLE_H, C_TITLE_BG);
  for (unsigned i = 0; i < sizeof(lines) / sizeof(lines[0]); i++) {
    int y = i == 0 ? 2 : 4 + (int)i * CH;
    text(lines[i], MARGIN_X + 2, y, i == 0 ? C_TITLE_FG : C_NUMI,
         i == 0 ? C_TITLE_BG : C_BG);
  }
  if (g_demo) return;
  /* wait for release, then any press */
  while (eadk_keyboard_scan() != 0) eadk_timing_msleep(10);
  eadk_keyboard_state_t s;
  while ((s = eadk_keyboard_scan()) == 0) eadk_timing_msleep(10);
  if (eadk_keyboard_key_down(s, eadk_key_home)) g_quit = true;
  g_prev_keys = s;
  redraw_all();
}

/* Handle one key press (edge). */
static void handle_key(int k) {
  bool mode_changed = false;
  bool input_changed = false;

  if (k == eadk_key_shift) {
    g_shift = !g_shift;
    mode_changed = true;
  } else if (k == eadk_key_alpha) {
    if (g_alpha == 0) { g_alpha = 1; g_caps = g_shift; }
    else if (g_alpha == 1) { g_alpha = 2; }
    else { g_alpha = 0; g_caps = false; }
    g_shift = false;
    mode_changed = true;
  } else if (k == eadk_key_exe || k == eadk_key_ok) {
    send_message();
    return;
  } else if (k == eadk_key_backspace) {
    if (g_shift) { g_ilen = 0; g_shift = false; mode_changed = true; }
    else if (g_ilen > 0) g_ilen--;
    g_input[g_ilen] = 0;
    input_changed = true;
  } else if (k == eadk_key_up || k == eadk_key_down) {
    int step = g_shift ? ROWS - 1 : 1;
    g_scroll += (k == eadk_key_up) ? step : -step;
    if (g_scroll < 0) g_scroll = 0;
    if (g_scroll > max_scroll()) g_scroll = max_scroll();
    if (g_shift) { g_shift = false; }
    draw_title();
    draw_transcript(false);
    return;
  } else if (k == eadk_key_back) {
    g_quit = true;
    return;
  } else if (k == eadk_key_home) {
    g_quit = true;
    return;
  } else if (k == eadk_key_var && g_alpha == 0) {
    new_chat();
    return;
  } else if (k == eadk_key_toolbox && g_alpha == 0) {
    show_help_screen();
    return;
  } else if (g_alpha) {
    char c = alpha_char(k);
    if (c) {
      if (c >= 'a' && c <= 'z' && (g_caps || g_shift)) c = c - 'a' + 'A';
      char s[2] = {c, 0};
      input_insert(s);
      input_changed = true;
      g_shift = false;
      if (g_alpha == 1) { g_alpha = 0; g_caps = false; }
      mode_changed = true;
    }
  } else {
    const char *s = g_shift ? shift_text(k) : NULL;
    if (!s) s = base_text(k);
    if (s) {
      input_insert(s);
      input_changed = true;
    }
    if (g_shift) { g_shift = false; mode_changed = true; }
  }
  if (mode_changed) draw_title();
  if (input_changed) draw_input();
}

static bool is_repeatable(int k) {
  return k == eadk_key_backspace || k == eadk_key_up || k == eadk_key_down;
}

/* Called by the engine between tokens: Back stops, Home stops and quits. */
static int ui_should_stop(void) {
  if (g_demo) return 0;
  eadk_keyboard_state_t s = eadk_keyboard_scan();
  eadk_keyboard_state_t pressed = s & ~g_prev_keys;
  g_prev_keys = s;
  if (eadk_keyboard_key_down(s, eadk_key_home)) { g_quit = true; return 1; }
  return eadk_keyboard_key_down(pressed, eadk_key_back) ? 1 : 0;
}

/* ------------------------------------------------------- simulator demo */
#if !PLATFORM_DEVICE
/* NUMI_DEMO="msg1|msg2|..." types each message through the same key handler
 * (alpha / shift sequences included), sends it, and finally writes a PNG of
 * the screen to $NUMI_SHOT. If NUMI_DEMO_LEAVE=1 the last message is typed
 * but not sent. Used for headless screenshots in the Epsilon simulator. */
static void demo_type_char(char c) {
  for (int k = 0; k <= eadk_key_exe; k++) {
    char lc = (c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c;
    if (lc >= 'a' && lc <= 'z' && alpha_char(k) == lc) {
      if (c != lc) handle_key(eadk_key_shift);
      handle_key(eadk_key_alpha);
      handle_key(k);
      return;
    }
  }
  for (int k = 0; k <= eadk_key_exe; k++) {
    const char *s = base_text(k);
    if (s && s[0] == c && s[1] == 0) { handle_key(k); return; }
  }
  for (int k = 0; k <= eadk_key_exe; k++) {
    const char *s = shift_text(k);
    if (s && s[0] == c && s[1] == 0) {
      handle_key(eadk_key_shift);
      handle_key(k);
      return;
    }
  }
  for (int k = 0; k <= eadk_key_exe; k++) {
    if (alpha_char(k) == c) {
      handle_key(eadk_key_alpha);
      handle_key(k);
      return;
    }
  }
}

static int run_demo(const char *script) {
  g_demo = true;
  const char *leave = getenv("NUMI_DEMO_LEAVE");
  const char *p = script;
  while (*p) {
    const char *end = strchr(p, '|');
    if (!end) end = p + strlen(p);
    for (const char *q = p; q < end; q++) demo_type_char(*q);
    bool last = *end == 0;
    if (!(last && leave && *leave == '1')) handle_key(eadk_key_exe);
    p = last ? end : end + 1;
  }
  const char *shot = getenv("NUMI_SHOT");
  sim_shot_png(shot ? shot : "numi.png");
  return 0;
}
#endif

/* ---------------------------------------------------------------- main */
int main(int argc, char *argv[]) {
  (void)argc;
  (void)argv;
  numi_should_stop = ui_should_stop;
  int rc = numi_init(numi_model);
  add_message(ROLE_SYS, rc == 0 ? "Numi is ready. Type a message, EXE to send. "
                                  "Toolbox = help."
                                : "Model failed to load.");
  redraw_all();

#if !PLATFORM_DEVICE
  const char *demo = getenv("NUMI_DEMO");
  if (demo) return run_demo(demo);
#endif

  g_prev_keys = eadk_keyboard_scan();
  uint64_t held_since = 0, last_repeat = 0;
  int held_key = -1;
  while (!g_quit) {
    eadk_keyboard_state_t s = eadk_keyboard_scan();
    eadk_keyboard_state_t pressed = s & ~g_prev_keys;
    g_prev_keys = s;
    uint64_t now = eadk_timing_millis();
    if (pressed) {
      for (int k = 0; k <= eadk_key_exe && !g_quit; k++) {
        if (!eadk_keyboard_key_down(pressed, (eadk_key_t)k)) continue;
        handle_key(k);
        if (is_repeatable(k)) { held_key = k; held_since = last_repeat = now; }
      }
    } else if (held_key >= 0 && eadk_keyboard_key_down(s, (eadk_key_t)held_key)) {
      if (now - held_since > 450 && now - last_repeat > 70) {
        last_repeat = now;
        handle_key(held_key);
      }
    } else {
      held_key = -1;
    }
    eadk_timing_msleep(12);
  }
  return 0;
}
