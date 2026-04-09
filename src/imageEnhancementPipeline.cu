// GPU-Accelerated Image Enhancement Pipeline
// Custom CUDA kernel for histogram equalisation + NPP contrast stretching.
// Processes a batch of .pgm images from an input directory.

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#define WINDOWS_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#pragma warning(disable : 4819)
#endif

#include <Exceptions.h>
#include <ImageIO.h>
#include <ImagesCPU.h>
#include <ImagesNPP.h>
#include <nppi.h>
#include <dirent.h>
#include <string.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include <helper_cuda.h>
#include <helper_string.h>

// ---------------------------------------------------------------------------
// Custom CUDA kernel: histogram equalisation on 8-bit grayscale image
// Each block handles one row; all 256-bin accumulation is done on device.
// ---------------------------------------------------------------------------
__global__ void histogramEqualiseKernel(const unsigned char *src,
                                        unsigned char *dst,
                                        int width, int height,
                                        const unsigned char *lut)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;
  int idx = y * width + x;
  dst[idx] = lut[src[idx]];
}

// Build the equalisation LUT on the host from a 256-bin histogram.
static void buildEqLUT(const int *hist, int numPixels, unsigned char *lut)
{
  long long cdf = 0;
  int cdf_min = -1;
  for (int i = 0; i < 256; ++i)
  {
    cdf += hist[i];
    if (cdf_min < 0 && cdf > 0)
      cdf_min = (int)cdf;
  }
  long long cdf_running = 0;
  for (int i = 0; i < 256; ++i)
  {
    cdf_running += hist[i];
    if (numPixels - cdf_min > 0)
    {
      lut[i] = (unsigned char)(((cdf_running - cdf_min) * 255) /
                               (numPixels - cdf_min));
    }
    else
    {
      lut[i] = (unsigned char)i;
    }
  }
}

// Collect all .pgm files under a directory.
static std::vector<std::string> collectPgmFiles(const std::string &dir)
{
  std::vector<std::string> files;
  DIR *dp = opendir(dir.c_str());
  if (!dp)
  {
    std::cerr << "Cannot open directory: " << dir << std::endl;
    return files;
  }
  struct dirent *ent;
  while ((ent = readdir(dp)) != nullptr)
  {
    std::string name(ent->d_name);
    if (name.size() > 4 && name.substr(name.size() - 4) == ".pgm")
      files.push_back(dir + "/" + name);
  }
  closedir(dp);
  return files;
}

// Pipeline: histogram equalisation (custom kernel) → NPP contrast stretch.
static void processImage(const std::string &inPath,
                         const std::string &outPath,
                         const std::string &mode)
{
  // Load image to host
  npp::ImageCPU_8u_C1 hostSrc;
  npp::loadImage(inPath, hostSrc);

  int W = (int)hostSrc.width();
  int H = (int)hostSrc.height();
  int N = W * H;

  if (mode == "stretch")
  {
    // NPP-only contrast stretching via min/max linear remapping
    npp::ImageNPP_8u_C1 devSrc(hostSrc);
    npp::ImageNPP_8u_C1 devDst(W, H);
    NppiSize roi = {W, H};

    // Get min and max on device
    Npp8u minVal, maxVal;
    int bufSize = 0;
    NPP_CHECK_NPP(nppiMinMaxGetBufferHostSize_8u_C1R(roi, &bufSize));
    Npp8u *scratch = nullptr;
    cudaMalloc(&scratch, bufSize);
    NPP_CHECK_NPP(nppiMinMax_8u_C1R(devSrc.data(), devSrc.pitch(),
                                    roi, &minVal, &maxVal, scratch));
    cudaFree(scratch);

    NPP_CHECK_NPP(nppiSubC_8u_C1RSfs(devSrc.data(), devSrc.pitch(),
                                     minVal,
                                     devDst.data(), devDst.pitch(),
                                     roi, 0));

    double scale = 255.0 / (maxVal - minVal + 1);

    NPP_CHECK_NPP(nppiMulC_8u_C1RSfs(devDst.data(), devDst.pitch(),
                                     (Npp8u)scale,
                                     devDst.data(), devDst.pitch(),
                                     roi, 0));

    npp::ImageCPU_8u_C1 hostDst(devDst.size());
    devDst.copyTo(hostDst.data(), hostDst.pitch());
    saveImage(outPath, hostDst);
    nppiFree(devSrc.data());
    nppiFree(devDst.data());
    return;
  }

  // Default / "equalize": custom histogram equalisation kernel
  // 1. Compute histogram on host (simple; histogram is tiny)
  int hist[256] = {};
  const unsigned char *p = hostSrc.data();
  for (int i = 0; i < N; ++i)
    hist[p[i]]++;

  // 2. Build LUT on host
  unsigned char lut[256];
  buildEqLUT(hist, N, lut);

  // 3. Upload src + LUT, run kernel, download
  unsigned char *dSrc = nullptr;
  unsigned char *dDst = nullptr;
  unsigned char *dLut = nullptr;
  cudaMalloc(&dSrc, N);
  cudaMalloc(&dDst, N);
  cudaMalloc(&dLut, 256);

  cudaMemcpy(dSrc, hostSrc.data(), N, cudaMemcpyHostToDevice);
  cudaMemcpy(dLut, lut, 256, cudaMemcpyHostToDevice);

  dim3 block(16, 16);
  dim3 grid((W + 15) / 16, (H + 15) / 16);
  histogramEqualiseKernel<<<grid, block>>>(dSrc, dDst, W, H, dLut);
  cudaDeviceSynchronize();

  npp::ImageCPU_8u_C1 hostDst(W, H);
  cudaMemcpy(hostDst.data(), dDst, N, cudaMemcpyDeviceToHost);
  saveImage(outPath, hostDst);

  cudaFree(dSrc);
  cudaFree(dDst);
  cudaFree(dLut);

  // Optional second pass: NPP Gaussian blur for smoothing after equalisation
  if (mode == "all")
  {
    npp::ImageCPU_8u_C1 eqHost;
    npp::loadImage(outPath, eqHost);
    npp::ImageNPP_8u_C1 devEq(eqHost);
    npp::ImageNPP_8u_C1 devBlur(W, H);
    NppiSize roi = {W, H};
    NPP_CHECK_NPP(nppiFilterGauss_8u_C1R(devEq.data(), devEq.pitch(),
                                         devBlur.data(), devBlur.pitch(),
                                         roi, NPP_MASK_SIZE_3_X_3));
    npp::ImageCPU_8u_C1 blurHost(devBlur.size());
    devBlur.copyTo(blurHost.data(), blurHost.pitch());
    saveImage(outPath, blurHost);
    nppiFree(devEq.data());
    nppiFree(devBlur.data());
  }
}

static void printUsage(const char *prog)
{
  printf("\nUsage:\n");
  printf("  %s --input=<dir> --output=<dir> [--mode=<equalize|stretch|all>]\n",
         prog);
  printf("\nModes:\n");
  printf("  equalize  Custom CUDA histogram equalisation kernel (default)\n");
  printf("  stretch   NPP-based contrast stretching (min/max linear)\n");
  printf("  all       Histogram equalisation followed by NPP Gaussian blur\n");
  printf("\nExample:\n");
  printf("  %s --input=data/input --output=data/output --mode=all\n\n", prog);
}

static void printDeviceInfo()
{
  const NppLibraryVersion *v = nppGetLibVersion();
  printf("NPP %d.%d.%d | ", v->major, v->minor, v->build);
  int drv, rt;
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  printf("CUDA driver %d.%d | runtime %d.%d\n",
         drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);
}

int main(int argc, char *argv[])
{
  printf("\n=== GPU Image Enhancement Pipeline ===\n\n");
  findCudaDevice(argc, (const char **)argv);
  printDeviceInfo();

  if (checkCmdLineFlag(argc, (const char **)argv, "help"))
  {
    printUsage(argv[0]);
    return EXIT_SUCCESS;
  }

  char *inArg = nullptr, *outArg = nullptr, *modeArg = nullptr;
  if (checkCmdLineFlag(argc, (const char **)argv, "input"))
    getCmdLineArgumentString(argc, (const char **)argv, "input", &inArg);
  if (checkCmdLineFlag(argc, (const char **)argv, "output"))
    getCmdLineArgumentString(argc, (const char **)argv, "output", &outArg);
  if (checkCmdLineFlag(argc, (const char **)argv, "mode"))
    getCmdLineArgumentString(argc, (const char **)argv, "mode", &modeArg);

  std::string inputDir = inArg ? inArg : "data/input";
  std::string outputDir = outArg ? outArg : "data/output";
  std::string mode = modeArg ? modeArg : "equalize";

  printf("Input : %s\nOutput: %s\nMode  : %s\n\n",
         inputDir.c_str(), outputDir.c_str(), mode.c_str());

  auto files = collectPgmFiles(inputDir);
  if (files.empty())
  {
    std::cerr << "No .pgm files found in: " << inputDir << std::endl;
    printUsage(argv[0]);
    return EXIT_FAILURE;
  }
  printf("Images found: %zu\n\n", files.size());

  system(("mkdir -p " + outputDir).c_str());

  int ok = 0, fail = 0;
  auto t0 = std::chrono::high_resolution_clock::now();

  for (const auto &inPath : files)
  {
    std::string base = inPath.substr(inPath.rfind('/') + 1);
    std::string stem = base.substr(0, base.rfind('.'));
    std::string outPath = outputDir + "/" + stem + "_" + mode + ".pgm";
    try
    {
      processImage(inPath, outPath, mode);
      printf("[OK]   %s\n", base.c_str());
      ok++;
    }
    catch (npp::Exception &e)
    {
      std::cerr << "[FAIL] " << base << ": " << e << std::endl;
      fail++;
    }
    catch (...)
    {
      std::cerr << "[FAIL] " << base << ": unknown error\n";
      fail++;
    }
  }

  double elapsed =
      std::chrono::duration<double>(
          std::chrono::high_resolution_clock::now() - t0)
          .count();

  printf("\n=== Summary ===\n");
  printf("Processed : %d / %zu\n", ok, files.size());
  printf("Failed    : %d\n", fail);
  printf("Wall time : %.3f s  (avg %.2f ms/image)\n",
         elapsed, ok > 0 ? elapsed / ok * 1000.0 : 0.0);

  return fail == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
