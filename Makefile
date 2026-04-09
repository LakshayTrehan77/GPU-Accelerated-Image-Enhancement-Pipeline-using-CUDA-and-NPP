# Makefile for GPU Image Enhancement Pipeline (Capstone)
# Linux/macOS only. Requires CUDA 11+ and CUDA Samples headers.

CUDA_PATH   ?= /usr/local/cuda
SAMPLE_DIR  ?= /usr/local/cuda/samples

NVCC         = $(CUDA_PATH)/bin/nvcc
INCLUDES     = -I$(CUDA_PATH)/include \
               -I$(SAMPLE_DIR)/common/inc 
			   
CXXFLAGS     = -std=c++14 -O2 $(INCLUDES)

LDFLAGS      = -L$(CUDA_PATH)/lib64 \
               -lcudart \
               -lnppc -lnppial -lnppicc -lnppidei \
               -lnppif -lnppig -lnppim -lnppist \
               -lnppisu -lnppitc \
			   -lfreeimage

SRC_DIR      = src
BIN_DIR      = bin
TARGET       = $(BIN_DIR)/gpuEnhance
SRC = $(SRC_DIR)/imageEnhancementPipeline.cu

.PHONY: all clean data help

all: $(TARGET)

$(TARGET): $(SRC)
	mkdir -p $(BIN_DIR)
	$(NVCC) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# Generate synthetic test images (Python3 + Pillow required)
data:
	python3 scripts/generate_images.py --count 150 --outdir data/input

clean:
	rm -rf $(BIN_DIR)

help:
	@echo ""
	@echo "Targets:"
	@echo "  make           Build the binary -> bin/gpuEnhance"
	@echo "  make data      Generate 150 synthetic PGM test images"
	@echo "  make clean     Remove build output"
	@echo ""
	@echo "Override paths:"
	@echo "  make CUDA_PATH=/path/to/cuda SAMPLE_DIR=/path/to/cuda-samples"
	@echo ""
	@echo "Run:"
	@echo "  ./run.sh [equalize|stretch|all]"
	@echo "  $(TARGET) --input=data/input --output=data/output --mode=all"
	@echo ""
