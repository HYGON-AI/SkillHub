# Stage Card: Method Selection And Branches

## Before picking

1. Confirm iterv1 semantic pre-pass done (or Logic carried forward).
2. If memory gate triggered, finish `02_memory_audit.md` first.
3. Read `state.json`, `roofline.json`, `hcu_top.json`, KB status, IRs / `memory_access_audit.json`.

## How to pick (do not read the whole catalog)

1. Open `references/triton_method_registry.json`.
2. For each positive axis budget, scan ids by priority; select ≤2 methods per axis (total 1–6).
3. For each candidate id, jump to that section in `references/triton_optimization_catalog.md` only.
4. Skip: already tried (unless evidence changed), arch/dtype/layout blocks, tile illegality, `waves_per_eu`, prior implementation failure.
5. Record selected + skipped_higher in `methods.json`; explain in `analysis.md`.
6. Run `validate_methods.py`.

## methods.json sketch

```json
{
  "iter": 1,
  "methods": [
    {
      "id": "triton.vectorized_load_store",
      "name": "Vectorized Load/Store",
      "axis": "memory",
      "priority": 3,
      "description": "...",
      "skipped_higher": [
        {"id": "triton.coalesced_load_store", "priority": 1, "reason": "already_selected"}
      ]
    }
  ]
}
```

`skipped_higher[].reason`: `already_selected` | `arch_incompatible` | `feature_unavailable` | `skip_condition` | `no_trigger`.

## Branches

```text
iterv{i}/branches/b1/kernel.py   # required; thin adapter OK
iterv{i}/branches/b1/config.json # optional
```

Same methods, different motivated tiles/configs. Keep `xxx` frozen. Preserve shape semantics or mark contract-narrowing. MMAC: `BLOCK_M,N >= 16`, power-of-two blocks.
