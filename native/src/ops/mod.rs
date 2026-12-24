//! Shared compute kernels (elementwise, packed linear GEMM, and blocked online attention).

pub mod attention;
pub mod elementwise;
pub mod linear;

pub use attention::{
    AttentionMask, AttentionWorkspace, BatchAttentionScratch, Int8PackedKeys, Int8PackedValues,
    PrepackedKeys, VarlenAttentionScratch, attention_online, attention_online_packed,
    attention_online_stripe, attention_scratch_len, bidirectional_batch_attention,
    deterministic_kv_splits, reduce_split_kv_stripes, varlen_gqa_attention,
    with_attention_workspace,
};
pub use elementwise::{
    add_in_place, apply_rope_row, axpy_scaled, clamp_in_place, clamp_into, dot, exp_rows_in_place,
    gelu_exact_in_place, gelu_mul_in_place, gelu_tanh_in_place, glu_rows, l2_normalize_prefix_rows,
    l2_normalize_rows, layer_norm, layer_norm_no_bias_relu_in_place, rms_norm, rms_norm_add_into,
    rms_norm_add_scaled_into, rms_norm_in_place, row_maxes, scatter_heads_row_major,
    sigmoid_in_place, silu_in_place,
};
pub use linear::{LinearPart, linear, linear_fused};
