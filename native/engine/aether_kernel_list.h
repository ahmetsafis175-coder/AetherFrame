// The list of compute kernels, in one place. Used by the engine (enum), the CPU backend (dispatch table) and the
// D3D11 backend (one compiled shader per entry CS_<name>).
#pragma once
#define AE_KERNEL_LIST(X) \
  X(luma_down) X(thumb_down) X(pyr_down) X(fill) X(blur_h) X(blur_v) \
  X(lk_warp) X(lk_prod) X(lk_solve) X(lk_mix) X(median3) X(flow_up) \
  X(proj_weight) X(splat) X(splat_resolve) X(pp_top) X(pp_up) X(occl_cues) \
  X(static_diff) X(cut_rows) X(cut_final) X(synth) X(blit) X(clear_buf) X(scale) X(sharpen)
