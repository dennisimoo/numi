/* PLACEHOLDER model blob so the app links before training is done.
 * Replace by the generated file from engine/export.py:
 *   python engine/export.py --ckpt ... --tok ... --out numi.bin --carray app/model/numi_model.c
 * or point the build at it: make MODEL_C=/path/to/numi_model.c
 * The array is const, so it stays in the app's flash image (not RAM). */
#include <stdint.h>
__attribute__((aligned(4))) const uint8_t numi_model[] = {'N', 'U', 'M', 'I', 0, 0, 0, 0};
