#pragma once

#include <cstdint>

#include "boundary_transport_elasticity/core/common.h"

namespace bte {

// Counter-based hashing primitives shared by every Monte Carlo driver (CPU and
// CUDA). These are stateless: a stream is addressed purely by its integer key,
// so identical keys produce identical variates on host and device. That is what
// makes the CPU/GPU parity tests meaningful.
//
// mix_bits is the finalizer of the SplitMix64 / Murmur3 family. random_unit maps
// a key to a uniform double in [0, 1).

BTE_HD BTE_INLINE uint64_t mix_bits(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

BTE_HD BTE_INLINE double random_unit(uint64_t seed) {
  const uint64_t bits = mix_bits(seed);
  return static_cast<double>(bits & 0x1fffffffffffffULL) /
         static_cast<double>(0x1fffffffffffffULL);
}

// Deterministic per-draw key. Combining the axes with distinct odd multipliers
// (rather than the plain XOR used in v1, which collided across (site, sample)
// pairs) gives a well-separated stream for every (seed, iteration, site, sample,
// dim) tuple. This is a lightweight stand-in for Philox until Phase 3 wires in a
// full counter-based generator; it already removes the v1 collision antipattern.
BTE_HD BTE_INLINE uint64_t stream_key(
    uint64_t seed,
    uint64_t iteration,
    uint64_t site,
    uint64_t sample,
    uint64_t dim) {
  uint64_t k = seed;
  k = mix_bits(k + 0x9e3779b97f4a7c15ULL * (iteration + 1));
  k = mix_bits(k + 0xbf58476d1ce4e5b9ULL * (site + 1));
  k = mix_bits(k + 0x94d049bb133111ebULL * (sample + 1));
  k = mix_bits(k + 0xd6e8feb86659fd93ULL * (dim + 1));
  return k;
}

}  // namespace bte
