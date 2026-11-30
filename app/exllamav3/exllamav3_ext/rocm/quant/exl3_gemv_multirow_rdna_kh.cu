// Multi-row GEMV launch sites, half widths 1.5 / 2.5 / 3.5 bpw (see exl3_gemv_multirow_rdna_sites.cuh)

#define EXL3_MR_SITES_IMPL
#include "exl3_gemv_multirow_rdna_sites.cuh"

EXL3_MR_INSTANTIATE_FDOT2(EXL3_HALF_BITS(1))
EXL3_MR_INSTANTIATE_FDOT2(EXL3_HALF_BITS(2))
EXL3_MR_INSTANTIATE_FDOT2(EXL3_HALF_BITS(3))
