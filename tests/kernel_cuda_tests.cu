#include <cuda_runtime.h>

#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/core/vec_math.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"

namespace bte::test {

struct KernelParityResult {
  Mat3 U;
  Mat3 T;
  Tensor3 gradU;
  Tensor3 gradT;
};

__global__ void compute_kernel_parity(
    KernelParityResult* out,
    Vec3 x,
    Vec3 y,
    Vec3 n_y,
    Material mat) {
  out[0].U = kelvin_U(x, y, mat);
  out[0].T = kelvin_T(x, y, n_y, mat);
  out[0].gradU = grad_x_U(x, y, mat);
  out[0].gradT = grad_x_T(x, y, n_y, mat);
}

KernelParityResult evaluate_on_gpu(Vec3 x, Vec3 y, Vec3 n_y, Material mat) {
  KernelParityResult* device = nullptr;
  KernelParityResult host{};
  cudaMalloc(&device, sizeof(KernelParityResult));
  compute_kernel_parity<<<1, 1>>>(device, x, y, n_y, mat);
  cudaDeviceSynchronize();
  cudaMemcpy(&host, device, sizeof(KernelParityResult), cudaMemcpyDeviceToHost);
  cudaFree(device);
  return host;
}

}  // namespace bte::test
