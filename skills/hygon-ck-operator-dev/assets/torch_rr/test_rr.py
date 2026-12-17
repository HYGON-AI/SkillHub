# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run after the local build. No fallback path can silently satisfy this test."""
import torch
import ck_rr_lab

def main():
    torch.manual_seed(318)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("a HIP-enabled HCU is required")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for m,n,k in [(256,256,128), (129,264,136), (257,520,256)]:
            # Small integer inputs allow an exact FP16 result and FP32 accumulation.
            x = torch.randint(-2,3,(m,k),device="cpu").float()
            w = torch.randint(-2,3,(k,n),device="cpu").float()
            ref = (x @ w).half()
            a, b = x.to("cuda", torch.float16), w.to("cuda", torch.float16)
            result = ck_rr_lab.forward(a,b)
            torch.cuda.current_stream().synchronize()
            torch.testing.assert_close(result.cpu(), ref, atol=0, rtol=0)
            print("PASS", m, n, k)
        for bad, reason in ((b[:, :-1].contiguous(), "unaligned K or N"),
                            (b.t().contiguous().t(), "packed rows only")):
            try:
                ck_rr_lab.forward(a,bad)
            except RuntimeError as exc:
                if reason not in str(exc):
                    raise
            else:
                raise AssertionError("input was not rejected: " + reason)
    print("PASS current-stream output and two refusal paths")

if __name__ == "__main__":
    main()
