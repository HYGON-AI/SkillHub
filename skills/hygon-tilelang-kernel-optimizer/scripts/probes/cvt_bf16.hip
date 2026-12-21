extern "C" __attribute__((global)) void probe_cast(
    const float* in, unsigned* out) {
    unsigned i = __builtin_amdgcn_workitem_id_x();
    out[i] = __builtin_bit_cast(
        unsigned, __builtin_hcu_cvt_pk_bf16_f32(in[2 * i], in[2 * i + 1], false));
}
