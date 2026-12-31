CC      = gcc
MPICC   = mpicc
CFLAGS += -Wall -g -O3
LDLIBS += -lm

# there's no -lrt on macos..
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
    LDLIBS += -lrt
endif

all: stencil stencil_mpi nathan_mpi

stencil: stencil.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

stencil_mpi: stencil_mpi.c
	$(MPICC) $(CFLAGS) $< -o $@ $(LDLIBS)

nathan_mpi: nathan_mpi.c
	$(MPICC) $(CFLAGS) $< -o $@ $(LDLIBS)

clean:
	-rm -f stencil stencil_mpi nathan_mpi

mrproper: clean
	-rm -f *~

archive: stencil.c Makefile
	( cd .. ; tar czf stencil.tar.gz stencil/ )

.PHONY: all clean mrproper archive
