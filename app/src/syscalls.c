/* Weak newlib syscall stubs for the device build. newlib-nano's abort()
 * (pulled in by e.g. libm/strtod error paths) references these; EADK apps
 * have no process model, so they just stop. Device build only. */
__attribute__((weak, noreturn)) void _exit(int code) {
  (void)code;
  for (;;) {
  }
}
__attribute__((weak)) int _kill(int pid, int sig) {
  (void)pid;
  (void)sig;
  return -1;
}
__attribute__((weak)) int _getpid(void) { return 1; }
