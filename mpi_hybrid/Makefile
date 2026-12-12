CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
MPI_CXX ?= mpicxx
BUILD_DIR ?= build

.PHONY: all clean
all: $(BUILD_DIR)/sop_mpi

$(BUILD_DIR)/sop_mpi: src/sop_mpi.cpp Makefile
	mkdir -p "$(BUILD_DIR)"
	$(MPI_CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(LDFLAGS) -o "$@" "$<" $(LDLIBS)
	printf '%s\n' '$(MPI_CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(LDFLAGS) -o $@ $< $(LDLIBS)' > "$(BUILD_DIR)/compiler.txt"
	$(MPI_CXX) --version >> "$(BUILD_DIR)/compiler.txt"
	$(MPI_CXX) -show >> "$(BUILD_DIR)/compiler.txt" 2>&1 || $(MPI_CXX) --showme >> "$(BUILD_DIR)/compiler.txt" 2>&1

clean:
	rm -f "$(BUILD_DIR)/sop_mpi" "$(BUILD_DIR)/sop_mpi_profile" "$(BUILD_DIR)/compiler.txt"

.PHONY: profile
profile: $(BUILD_DIR)/sop_mpi_profile

$(BUILD_DIR)/sop_mpi_profile: src/sop_mpi.cpp src/profile.hpp Makefile
	mkdir -p "$(BUILD_DIR)"
	$(MPI_CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp -DSOP_PROFILE $(LDFLAGS) -o "$@" "$<" $(LDLIBS)
