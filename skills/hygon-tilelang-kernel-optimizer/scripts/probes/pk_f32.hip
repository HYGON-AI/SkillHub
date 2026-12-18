using pair_t = float __attribute__((ext_vector_type(2)));

extern "C" __attribute__((global)) void probe_add(
    const pair_t* a, const pair_t* b, pair_t* out) {
    unsigned i = __builtin_amdgcn_workitem_id_x();
    out[i] = __builtin_hcu_pk_add_f32(a[i], b[i]);
}

extern "C" __attribute__((global)) void probe_mul(
    const pair_t* a, const pair_t* b, pair_t* out) {
    unsigned i = __builtin_amdgcn_workitem_id_x();
    out[i] = __builtin_hcu_pk_mul_f32(a[i], b[i]);
}

extern "C" __attribute__((global)) void probe_fma(
    const pair_t* a, const pair_t* b, const pair_t* c, pair_t* out) {
    unsigned i = __builtin_amdgcn_workitem_id_x();
    out[i] = __builtin_hcu_pk_fma_f32(a[i], b[i], c[i]);
}
