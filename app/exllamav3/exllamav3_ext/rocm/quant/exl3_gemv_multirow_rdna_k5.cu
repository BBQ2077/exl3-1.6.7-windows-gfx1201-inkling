// Multi-row GEMV launch sites, 5 bpw (see exl3_gemv_multirow_rdna_sites.cuh)

#define EXL3_MR_SITES_IMPL
#include "exl3_gemv_multirow_rdna_sites.cuh"

EXL3_MR_INSTANTIATE_FDOT2(5)
EXL3_MR_INSTANTIATE_WMMA(5)
