// Multi-row GEMV launch sites, 1 bpw (see exl3_gemv_multirow_rdna_sites.cuh)

#define EXL3_MR_SITES_IMPL
#include "exl3_gemv_multirow_rdna_sites.cuh"

EXL3_MR_INSTANTIATE_FDOT2(1)
EXL3_MR_INSTANTIATE_WMMA(1)
EXL3_MR_INSTANTIATE_TN(1)
