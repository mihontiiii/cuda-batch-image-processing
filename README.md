# CUDA Batch Image Processing: Grayscale, Gaussian Blur and Sobel Edge Detection

## Project description
This project processes a large batch of images on the GPU with custom CUDA kernels.
Every image in an input folder goes through a three-stage pipeline:

1. **Grayscale conversion** (`rgbToGray`): one thread per pixel converts BGR to luminance (0.299 R + 0.587 G + 0.114 B).
2. **5x5 Gaussian blur** (`gaussianBlur`): removes noise; the binomial 1-4-6-4-1 weights are stored in **constant memory** because every thread reads them.
3. **Sobel edge detection** (`sobel`): computes the horizontal and vertical gradients and writes the gradient magnitude.

Kernels use 16x16 thread blocks on a 2D grid and clamp at image borders. GPU time is measured per image with CUDA events,
both for the kernels alone and including host/device memory copies. Results are written to a log file.

## Dataset
The Coursera lab has no internet access, so the dataset is built from the two images that ship with the lab
(`sloth.png`, 1333x1000, and `Lena.pgm`, 512x512). `tools/make_tiles.cpp` cuts them into 128x128 tiles and adds
three variants of each tile (horizontal flip, 90-degree rotation, 180-degree rotation), giving **344 small images**
in `data/input/`. The two original full-size images are also processed separately (`data/large_input/`) to show the
result clearly.

## Results (NVIDIA L4)
- 344 images, 5.64 megapixels processed
- Kernel time: 7.1 ms in total, about 792 megapixels per second
- GPU time including memory copies: 21.4 ms in total
- Full-size images (sloth 1333x1000, Lena 512x512): 1.6 megapixels in 0.08 ms of kernel time

Memory transfers take about two thirds of the GPU time for such small images, so batching several images per
transfer or using CUDA streams would be the next optimisation.

Proof of execution:
- `logs/run_log.txt`: one line per image plus a summary
- `logs/run_log_large.txt`: the two full-size images
- `data/output/`: 344 edge images
- `data/large_output/`: `sloth_edges.png`, `Lena_edges.png`

## Project structure

    src/batch_process.cu   CUDA kernels and batch driver
    tools/make_tiles.cpp   dataset builder (tiling + flips/rotations, OpenCV)
    data/input/            344 input tiles
    data/output/           344 edge images
    data/large_input/      original full-size images
    data/large_output/     edge images of the full-size images
    logs/                  execution logs
    Makefile, run.sh       build and run scripts

## Build and run
Requirements: CUDA toolkit, OpenCV 4 (`pkg-config opencv4`), g++.

```bash
./run.sh                      # builds, creates the tiles if missing, processes all images
# or step by step
make build
make data
make run
./bin/batch_process.exe <input_dir> <output_dir> <log_file>
```

## Challenges and lessons learned
- No internet in the lab, so the dataset had to be generated locally from the available images.
- Border handling: neighbour reads are clamped to the image so every thread stays in bounds.
- For small images the copies dominate the run time, which shows why batching and overlapping transfers matter on GPUs.
