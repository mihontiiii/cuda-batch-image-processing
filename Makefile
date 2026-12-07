.RECIPEPREFIX = >
NVCC = nvcc
OPENCV = `pkg-config --cflags --libs opencv4`

.PHONY: build tools data run clean

build:
> mkdir -p bin
> $(NVCC) --std c++17 -Wno-deprecated-gpu-targets src/batch_process.cu -o bin/batch_process.exe $(OPENCV)

tools:
> mkdir -p bin
> g++ -std=c++17 tools/make_tiles.cpp -o bin/make_tiles.exe $(OPENCV)

data: tools
> mkdir -p data/input
> ./bin/make_tiles.exe data/input 128 ../boxFilterNPP/sloth.png ../boxFilterNPP/Lena.pgm

run: build
> mkdir -p data/output logs
> ./bin/batch_process.exe data/input data/output logs/run_log.txt

clean:
> rm -rf bin data/output logs/run_log.txt
