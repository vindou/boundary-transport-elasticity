#pragma once

#ifdef __CUDACC__
#define BTE_HD __host__ __device__
#define BTE_INLINE __forceinline__
#else
#define BTE_HD
#define BTE_INLINE inline
#endif
