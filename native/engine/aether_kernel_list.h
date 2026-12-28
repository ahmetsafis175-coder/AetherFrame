// The list of compute kernels, in one place. The ai_* kernels live in shaders/aether_ai.hlsl and are optional (see Backend::hasKernel). Used by the engine (enum), the CPU backend (dispatch table) and the
// D3D11 backend (one compiled shader per entry CS_<name>).
#pragma once
#define AE_KERNEL_LIST(X) \
  X(luma_down) X(thumb_down) X(pyr_down) X(fill) X(blur_h) X(blur_v) \
  X(lk_warp) X(lk_prod) X(lk_solve) X(lk_mix) X(median3) X(flow_cand) X(flow_up) \
  X(proj_weight) X(splat) X(splat_resolve) X(pp_top) X(pp_up) X(occl_cues) X(proj_advect) \
  X(static_diff) X(static_dilate) X(static_gate) X(cut_rows) X(cut_final) X(synth) X(mblur) X(blit) X(clear_buf) X(scale) X(sharpen) \
  X(ai_sr0) X(ai_sr1) X(ai_sr2) X(ai_sr3) X(ai_srout) X(ai_compose)
