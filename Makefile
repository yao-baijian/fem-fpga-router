NVCC ?= nvcc
ARCH ?= sm_89
NVCC_FLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fopenmp
RWJAR ?= $(shell python3 -c "import rapidwright, os; print(os.path.join(os.path.dirname(rapidwright.__file__), 'rapidwright-2025.1.3-standalone-lin64.jar'))" 2>/dev/null)

.PHONY: all cuda java clean

all: cuda java

cuda: gpu_femroute

gpu_femroute: cuda/gpu_femroute.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

gpu_femroute_v10_exp: cuda/gpu_femroute_v10_exp.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

java:
	@test -n "$(RWJAR)" || (echo "Set RWJAR=/path/to/rapidwright-standalone.jar" && exit 1)
	mkdir -p build/classes
	find src -name "*.java" > build/sources.list
	javac -cp "$(RWJAR)" -d build/classes @build/sources.list

clean:
	rm -rf build gpu_femroute gpu_femroute_v10_exp
