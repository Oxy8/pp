CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
PYTHON ?= python3
BUILD_DIR ?= build
RESULTS ?= results/sequential-$(shell date -u +%Y%m%dT%H%M%SZ)

.PHONY: all test benchmark clean
all: $(BUILD_DIR)/sop_seq

$(BUILD_DIR)/sop_seq: src/sop_seq.cpp Makefile
	mkdir -p "$(BUILD_DIR)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o "$@" "$<" $(LDLIBS)
	printf '%s\n' '$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)' > "$(BUILD_DIR)/compiler.txt"
	$(CXX) --version >> "$(BUILD_DIR)/compiler.txt"

test: $(BUILD_DIR)/sop_seq
	$(PYTHON) scripts/harness.py test --binary "$(BUILD_DIR)/sop_seq"

benchmark: $(BUILD_DIR)/sop_seq
	$(PYTHON) scripts/harness.py benchmark --binary "$(BUILD_DIR)/sop_seq" --build-info "$(BUILD_DIR)/compiler.txt" --output "$(RESULTS)"

clean:
	rm -f "$(BUILD_DIR)/sop_seq" "$(BUILD_DIR)/compiler.txt"
