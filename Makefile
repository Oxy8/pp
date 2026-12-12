CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
MPI_CXX ?= mpicxx
PYTHON ?= python3
RESULTS ?= results/sequential-$(shell date -u +%Y%m%dT%H%M%SZ)

.PHONY: all mpi test benchmark clean
all: build/sop_seq

mpi: build/sop_mpi

build/sop_seq: src/sop_seq.cpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)
	printf '%s\n' '$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)' > build/compiler.txt
	$(CXX) --version >> build/compiler.txt

build/sop_mpi: src/sop_mpi.cpp Makefile
	mkdir -p build
	$(MPI_CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

test: build/sop_seq
	$(PYTHON) scripts/harness.py test --binary build/sop_seq

benchmark: build/sop_seq
	$(PYTHON) scripts/harness.py benchmark --binary build/sop_seq --build-info build/compiler.txt --output "$(RESULTS)"

clean:
	rm -rf build
