.PHONY: all mpi test benchmark clean
all:
	$(MAKE) -C sequential

mpi:
	$(MAKE) -C mpi_baseline

test benchmark:
	$(MAKE) -C sequential $@

clean:
	$(MAKE) -C sequential clean
	$(MAKE) -C mpi_baseline clean
