#pragma once

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) ||                 \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 &&           \
     __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300)
#define SEPPIA_HAS_SM120_FAMILY 1
#else
#define SEPPIA_HAS_SM120_FAMILY 0
#endif

#if SEPPIA_HAS_SM120_FAMILY || defined(__CUDA_ARCH_FEAT_SM100_ALL) ||                             \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000)
#define SEPPIA_HAS_BLACKWELL_CVT 1
#else
#define SEPPIA_HAS_BLACKWELL_CVT 0
#endif
