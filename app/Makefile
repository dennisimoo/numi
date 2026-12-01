# Numi - NumWorks external app (.nwa) build.
#
#   make                 -> numi.nwa (device, Cortex-M7, arm-none-eabi-gcc)
#   make check           -> build/device/numi.bin (nwlink relocation check)
#   make install         -> install numi.nwa on a USB-connected calculator
#   make sim             -> build/simulator/numi.nwb (host dylib for the Epsilon simulator)
#   make run             -> launch the macOS Epsilon simulator with the app (GUI)
#   make shot            -> headless scripted demo, writes screenshots/numi_chat.png
#   make size            -> section sizes of numi.nwa
#
# Engine: ENGINE=stub (default, src/numi_stub.c) or ENGINE=real ($(ENGINE_DIR)/numi.c).
# Model : MODEL_C (default model/numi_model.c) must define const uint8_t numi_model[].
#         Generate it with engine/export.py --carray, or `make MODEL_C=path/to/numi_model.c`.

Q ?= @
APP = numi
PLATFORM ?= device

ENGINE_DIR ?= ../engine
MODEL_C ?= model/numi_model.c
ENGINE ?= stub
ENGINE_SRC ?= $(if $(filter real,$(ENGINE)),$(ENGINE_DIR)/numi.c,src/numi_stub.c)

# Local, pruned Arm GNU toolchain 12.2 (tools/../toolchain); falls back to PATH.
TOOLCHAIN_BIN := $(wildcard $(CURDIR)/toolchain/bin)
ARM_CC := $(if $(TOOLCHAIN_BIN),$(TOOLCHAIN_BIN)/arm-none-eabi-gcc,arm-none-eabi-gcc)
ARM_SIZE := $(if $(TOOLCHAIN_BIN),$(TOOLCHAIN_BIN)/arm-none-eabi-size,arm-none-eabi-size)

# nwlink 1.0.0 = current SDK (eadk.h + wasm linker). 0.0.16 (used by the 2022
# epsilon-sample-app-c) crashes on Node >= 21 ("Cannot set property navigator").
NWLINK = npx --yes -- nwlink@1.0.0

SIMULATOR ?= $(CURDIR)/epsilon-src/epsilon/output/release/macos/epsilon.app/Contents/MacOS/Epsilon
SIM_TMP ?= $(CURDIR)/build/simulator/.fb.png

SOURCES = src/main.c src/syscalls.c $(ENGINE_SRC) $(MODEL_C)

BUILD_DEV = build/device
BUILD_SIM = build/simulator

obj = $(addprefix $(2)/,$(addsuffix .o,$(notdir $(basename $(1)))))
vpath %.c src $(dir $(ENGINE_SRC)) $(dir $(MODEL_C)) tools/sim

COMMON_CFLAGS = -MMD -MP -std=c99 -Wall -Wextra -Wno-unused-parameter -Isrc -I$(ENGINE_DIR)

# ---------------------------------------------------------------- device
DEV_CFLAGS := $(shell $(NWLINK) eadk-cflags-device) $(COMMON_CFLAGS) -Os -ggdb \
  -fdata-sections -ffunction-sections -flto -fno-fat-lto-objects \
  -fwhole-program -fvisibility=internal
DEV_LDFLAGS := $(shell $(NWLINK) eadk-ldflags-device) --specs=nano.specs \
  -Wl,-e,main -Wl,-u,eadk_app_name -Wl,-u,eadk_app_icon -Wl,-u,eadk_api_level \
  -Wl,--gc-sections -flinker-output=nolto-rel

DEV_OBJS = $(call obj,$(SOURCES),$(BUILD_DEV)) $(BUILD_DEV)/icon.o

.PHONY: all build
all build: $(APP).nwa

$(APP).nwa: $(DEV_OBJS)
	@echo "LD      $@"
	$(Q) $(ARM_CC) $(DEV_CFLAGS) $(DEV_LDFLAGS) $^ -lm -o $@

$(BUILD_DEV)/%.o: %.c | $(BUILD_DEV)
	@echo "CC      $<"
	$(Q) $(ARM_CC) $(DEV_CFLAGS) -c $< -o $@

$(BUILD_DEV)/icon.o: src/icon.png | $(BUILD_DEV)
	@echo "ICON    $<"
	$(Q) $(NWLINK) png-icon-o $< $@

.PHONY: check
check: $(BUILD_DEV)/$(APP).bin
$(BUILD_DEV)/$(APP).bin: $(APP).nwa
	@echo "BIN     $@"
	$(Q) $(NWLINK) nwa-bin $< $@

.PHONY: install
install: $(APP).nwa
	$(Q) $(NWLINK) install-nwa $<

.PHONY: size
size: $(APP).nwa
	$(Q) $(ARM_SIZE) -A $< | grep -v '^\.\(debug\|comment\|ARM\)' ; ls -l $<

# ------------------------------------------------------------- simulator
SIM_CFLAGS := $(shell $(NWLINK) eadk-cflags-simulator) $(COMMON_CFLAGS) -Itools/sim -O0 -g
SIM_LDFLAGS := $(shell $(NWLINK) eadk-ldflags-simulator) -Wl,-undefined,dynamic_lookup -lz
SIM_OBJS = $(call obj,$(filter-out src/syscalls.c,$(SOURCES)) tools/sim/sim_shot.c,$(BUILD_SIM))

.PHONY: sim
sim: $(BUILD_SIM)/$(APP).nwb

$(BUILD_SIM)/$(APP).nwb: $(SIM_OBJS)
	@echo "LD      $@"
	$(Q) clang $^ $(SIM_LDFLAGS) -o $@

$(BUILD_SIM)/%.o: %.c | $(BUILD_SIM)
	@echo "CC(sim) $<"
	$(Q) clang $(SIM_CFLAGS) -c $< -o $@

.PHONY: run
run: $(BUILD_SIM)/$(APP).nwb
	$(SIMULATOR) --nwb $<

SHOT ?= numi_chat.png
DEMO ?= hello Numi|What is 12*7+5?|Tell me a Joke
.PHONY: shot
shot: $(BUILD_SIM)/$(APP).nwb | screenshots
	NUMI_DEMO="$(DEMO)" NUMI_DEMO_LEAVE=$(LEAVE) NUMI_SHOT=$(CURDIR)/screenshots/$(SHOT) \
	  $(SIMULATOR) --headless --take-screenshot $(SIM_TMP) --nwb $<
	@echo "wrote screenshots/$(SHOT)"

# ----------------------------------------------------------------- misc
-include $(wildcard $(BUILD_DEV)/*.d $(BUILD_SIM)/*.d)

$(BUILD_DEV) $(BUILD_SIM) screenshots:
	$(Q) mkdir -p $@

.PHONY: clean
clean:
	rm -rf build $(APP).nwa
