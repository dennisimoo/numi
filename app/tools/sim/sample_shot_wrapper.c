/* Wraps the upstream sample app for a headless screenshot. The sample's main is
 * compiled as sample_main (-Dmain=sample_main). In --headless mode the EADK
 * simulator layer calls exit(0) on the first keyboard scan (no input source ->
 * Termination event), so we dump the framebuffer from an atexit() hook. */
#include <stdlib.h>
#include "sim_shot.h"
int sample_main(int argc, char *argv[]);
static void shot(void) {
  const char *p = getenv("SHOT");
  sim_shot_png(p ? p : "screenshot.png");
}
int main(int argc, char *argv[]) {
  atexit(shot);
  return sample_main(argc, argv);
}
