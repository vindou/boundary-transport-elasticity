#pragma once

namespace bte {

// Selects which Monte Carlo backend a solver/query entry point runs on.
//   kAuto   -> CUDA if the library was built with BTE_WITH_CUDA and a device is
//              available at runtime, otherwise the CPU reference driver.
//   kCpu    -> always the CPU reference driver (serial / OpenMP).
//   kCuda   -> always CUDA; throws if the library was built without CUDA.
// The CPU and CUDA drivers share one numerical implementation (the BTE_HD *_site
// kernels), so kCpu and kCuda agree to floating-point tolerance for a given seed.
enum class ComputeBackend {
  kAuto = 0,
  kCpu = 1,
  kCuda = 2,
};

// True when the library was compiled with CUDA support. Defined in a single TU.
bool bte_cuda_available();

}  // namespace bte
