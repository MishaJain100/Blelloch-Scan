TARGET   := stream_compaction
SRCS     := main.cu compaction.cu

NVCC     := nvcc
NVCCFLAGS := -std=c++17 -O3 -use_fast_math -lineinfo --generate-code arch=compute_86,code=sm_86

all: $(TARGET)

$(TARGET): $(SRCS) compaction.cuh
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRCS)

debug: NVCCFLAGS += -G -g -O0
debug: $(TARGET)

run: all
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o ncu_report.txt

.PHONY: all debug run profile clean