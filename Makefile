CC = gcc
CFLAGS = -Wall -Wextra -g -O2 -mcpu=cortex-a53 -mfpu=neon-fp-armv8 -mfloat-abi=hard
LDLIBS = -lm

TARGETS := matmul matmul_neon

.PHONY: all clean

all: $(TARGETS)

matmul: matmul.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

matmul_neon: matmul_neon.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f *.o program
