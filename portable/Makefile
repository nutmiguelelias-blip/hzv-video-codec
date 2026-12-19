# Makefile for portable C99 libhz + hz CLI
# Usage:
#   make
#   make CC=clang CFLAGS="-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off"
#   make HZ_NO_THREADS=1

CC       ?= cc
AR       ?= ar
CFLAGS   ?= -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
CPPFLAGS ?=
LDFLAGS  ?=
LDLIBS   ?= -lm

BUILD_DIR ?= build
INC_DIR   := include
SRC_DIR   := src

SRCS := $(SRC_DIR)/hz_common.c
DEFS := -DHZ_NO_THREADS

HZA_SRCS := $(wildcard $(SRC_DIR)/hza_*.c)
ifneq ($(HZA_SRCS),)
  ifneq ($(wildcard $(INC_DIR)/hza.h),)
    SRCS += $(HZA_SRCS)
    DEFS += -DHZ_HAVE_HZA -DHZV_ENABLE_HZA
  endif
endif

HZV_SRCS := $(wildcard $(SRC_DIR)/hzv_*.c)
ifneq ($(HZV_SRCS),)
  ifneq ($(wildcard $(INC_DIR)/hzv.h),)
    SRCS += $(HZV_SRCS)
    DEFS += -DHZ_HAVE_HZV
  endif
endif

OBJS := $(patsubst $(SRC_DIR)/%.c,$(BUILD_DIR)/%.o,$(SRCS))
LIB  := $(BUILD_DIR)/libhz.a
CLI  := $(BUILD_DIR)/hz

.PHONY: all clean test

all: $(LIB) $(CLI)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CPPFLAGS) $(DEFS) -I$(INC_DIR) -c $< -o $@

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(CLI): cli/hz_main.c $(LIB)
	$(CC) $(CFLAGS) $(CPPFLAGS) $(DEFS) -I$(INC_DIR) cli/hz_main.c $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

test: $(CLI)
	$(CLI) version
	$(CLI) selftest

clean:
	rm -rf $(BUILD_DIR)
