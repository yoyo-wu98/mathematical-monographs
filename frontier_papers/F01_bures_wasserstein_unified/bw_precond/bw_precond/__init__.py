"""Bures-Wasserstein preconditioning and CPU-verifiable FP4 QDQ v3."""
__version__ = "3.10.0"
from .quant import (ScaleAudit, quantize_mxfp4, quantize_nvfp4, encode_e4m3,
                    decode_e4m3, pack_mxfp4_with_scale, pack_nvfp4, unpack_nvfp4,
                    MX_RMS_C, NV_RMS_C, NV_RMS_C_FIRST_CELL)
from .solvers import (BWFull, BlockScore, DLR, Kron, Shared, choose_kron_factors,
                      compute_block_balancer, compute_fisher_weight_gram, cs_diagonal,
                      solve_bw_dkron, solve_bw_dlr, solve_bw_dlr_path, solve_bw_full,
                      solve_bw_full_lowrank_w, solve_bw_minimax_ball,
                      solve_bw_minimax_shrink, solve_bw_shared)
from .layers import (BWLinear, BWSharedInputGroup, compute_layer_flops_overhead,
                     rotate_butterfly, rotate_h32)
from .predictor import (Option, TransformOption, LayerPlan, design_optimal_plan, gaussian_rate_distortion,
                        gaussian_bilinear_converse, gaussian_spectrum_free_bound,
                        gaussian_codec_moments, fisher_loss_proxy, measured_qdq_loss,
                        orthogonal_wall, predict_layer, predict_model)
