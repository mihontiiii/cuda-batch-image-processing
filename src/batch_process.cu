// Batch GPU image processing: grayscale -> 5x5 Gaussian blur -> Sobel edge detection
// Every image in the input directory is processed with custom CUDA kernels.
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <dirent.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(err__), __FILE__, __LINE__);             \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// 5x5 Gaussian kernel weights live in constant memory (read by every thread)
__constant__ float c_gauss[25];

// BGR (OpenCV order) to grayscale using luminance weights
__global__ void rgbToGray(const uchar3 *in, unsigned char *out, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h)
    {
        uchar3 p = in[y * w + x];
        out[y * w + x] = (unsigned char)(0.114f * p.x + 0.587f * p.y + 0.299f * p.z + 0.5f);
    }
}

// 5x5 Gaussian blur with clamped borders
__global__ void gaussianBlur(const unsigned char *in, unsigned char *out, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy)
    {
        int yy = min(max(y + dy, 0), h - 1);
        for (int dx = -2; dx <= 2; ++dx)
        {
            int xx = min(max(x + dx, 0), w - 1);
            sum += c_gauss[(dy + 2) * 5 + (dx + 2)] * in[yy * w + xx];
        }
    }
    out[y * w + x] = (unsigned char)(sum + 0.5f);
}

// Sobel gradient magnitude with clamped borders
__global__ void sobel(const unsigned char *in, unsigned char *out, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int xm = max(x - 1, 0), xp = min(x + 1, w - 1);
    int ym = max(y - 1, 0), yp = min(y + 1, h - 1);

    float tl = in[ym * w + xm], tc = in[ym * w + x], tr = in[ym * w + xp];
    float ml = in[y * w + xm],                       mr = in[y * w + xp];
    float bl = in[yp * w + xm], bc = in[yp * w + x], br = in[yp * w + xp];

    float gx = (tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl);
    float gy = (bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr);
    float mag = sqrtf(gx * gx + gy * gy);
    out[y * w + x] = (unsigned char)fminf(mag, 255.0f);
}

static bool hasImageExtension(const std::string &name)
{
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    const char *exts[] = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pgm", ".bmp"};
    for (const char *e : exts)
    {
        std::string ext(e);
        if (lower.size() >= ext.size() && lower.compare(lower.size() - ext.size(), ext.size(), ext) == 0)
            return true;
    }
    return false;
}

static std::vector<std::string> listImages(const std::string &dir)
{
    std::vector<std::string> files;
    DIR *d = opendir(dir.c_str());
    if (!d) return files;
    while (struct dirent *e = readdir(d))
    {
        std::string name = e->d_name;
        if (name != "." && name != ".." && hasImageExtension(name)) files.push_back(name);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    return files;
}

static std::string stem(const std::string &name)
{
    size_t dot = name.find_last_of('.');
    return dot == std::string::npos ? name : name.substr(0, dot);
}

int main(int argc, char **argv)
{
    std::string inputDir = argc > 1 ? argv[1] : "data/input";
    std::string outputDir = argc > 2 ? argv[2] : "data/output";
    std::string logPath = argc > 3 ? argv[3] : "logs/run_log.txt";

    std::ofstream log(logPath);
    auto logLine = [&](const std::string &s) {
        printf("%s\n", s.c_str());
        log << s << "\n";
    };

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    logLine(std::string("GPU: ") + prop.name);

    // Normalised 5x5 Gaussian weights (binomial 1-4-6-4-1)
    const float k1[5] = {1, 4, 6, 4, 1};
    float gauss[25];
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            gauss[i * 5 + j] = k1[i] * k1[j] / 256.0f;
    CUDA_CHECK(cudaMemcpyToSymbol(c_gauss, gauss, sizeof(gauss)));

    std::vector<std::string> files = listImages(inputDir);
    logLine("Input directory: " + inputDir + ", images found: " + std::to_string(files.size()));

    cudaEvent_t startTotal, startKernel, stopKernel, stopTotal;
    CUDA_CHECK(cudaEventCreate(&startTotal));
    CUDA_CHECK(cudaEventCreate(&startKernel));
    CUDA_CHECK(cudaEventCreate(&stopKernel));
    CUDA_CHECK(cudaEventCreate(&stopTotal));

    int processed = 0;
    double totalPixels = 0.0, totalKernelMs = 0.0, totalGpuMs = 0.0;

    for (const std::string &file : files)
    {
        cv::Mat img = cv::imread(inputDir + "/" + file, cv::IMREAD_COLOR);
        if (img.empty())
        {
            logLine("Skipping unreadable file: " + file);
            continue;
        }
        if (!img.isContinuous()) img = img.clone();

        int w = img.cols, h = img.rows;
        size_t nPix = (size_t)w * h;

        uchar3 *d_rgb;
        unsigned char *d_gray, *d_blur, *d_edges;
        CUDA_CHECK(cudaMalloc(&d_rgb, nPix * sizeof(uchar3)));
        CUDA_CHECK(cudaMalloc(&d_gray, nPix));
        CUDA_CHECK(cudaMalloc(&d_blur, nPix));
        CUDA_CHECK(cudaMalloc(&d_edges, nPix));

        dim3 block(16, 16);
        dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);

        CUDA_CHECK(cudaEventRecord(startTotal));
        CUDA_CHECK(cudaMemcpy(d_rgb, img.data, nPix * sizeof(uchar3), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(startKernel));
        rgbToGray<<<grid, block>>>(d_rgb, d_gray, w, h);
        gaussianBlur<<<grid, block>>>(d_gray, d_blur, w, h);
        sobel<<<grid, block>>>(d_blur, d_edges, w, h);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stopKernel));

        cv::Mat edges(h, w, CV_8UC1);
        CUDA_CHECK(cudaMemcpy(edges.data, d_edges, nPix, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(stopTotal));
        CUDA_CHECK(cudaEventSynchronize(stopTotal));

        float kernelMs = 0.0f, gpuMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kernelMs, startKernel, stopKernel));
        CUDA_CHECK(cudaEventElapsedTime(&gpuMs, startTotal, stopTotal));

        cv::imwrite(outputDir + "/" + stem(file) + "_edges.png", edges);

        CUDA_CHECK(cudaFree(d_rgb));
        CUDA_CHECK(cudaFree(d_gray));
        CUDA_CHECK(cudaFree(d_blur));
        CUDA_CHECK(cudaFree(d_edges));

        char line[512];
        snprintf(line, sizeof(line), "Processed %s (%dx%d): kernels %.4f ms, GPU total incl. copies %.4f ms",
                 file.c_str(), w, h, kernelMs, gpuMs);
        logLine(line);

        processed++;
        totalPixels += (double)nPix;
        totalKernelMs += kernelMs;
        totalGpuMs += gpuMs;
    }

    char summary[512];
    snprintf(summary, sizeof(summary),
             "SUMMARY: %d images, %.2f megapixels, kernel time %.3f ms, GPU time incl. copies %.3f ms, kernel throughput %.1f MPix/s",
             processed, totalPixels / 1e6, totalKernelMs, totalGpuMs,
             totalKernelMs > 0 ? (totalPixels / 1e6) / (totalKernelMs / 1000.0) : 0.0);
    logLine(summary);

    cudaEventDestroy(startTotal);
    cudaEventDestroy(startKernel);
    cudaEventDestroy(stopKernel);
    cudaEventDestroy(stopTotal);
    return processed > 0 ? 0 : 1;
}
