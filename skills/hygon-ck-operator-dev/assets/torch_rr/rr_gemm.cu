// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// See ../../NOTICE for the referenced CK example's attribution and MIT license.

// Eager inference example. A[M,K], B[K,N], C[M,N] are row-major FP16.
// Uses the HCU CK Universal GEMM adapter with FP32 accumulation.
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_universal_adapter.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include <cstdint>
#include <limits>

namespace rr {
namespace ct = ck_tile;
using H = ct::half_t;
using Row = ct::tensor_layout::gemm::RowMajor;
using Shape = ct::TileGemmShape<ct::sequence<256,256,32>, ct::sequence<2,2,1>,
                                ct::sequence<32,32,16>>;
using Part = ct::GemmSpatiallyLocalTilePartitioner<Shape,8,4>;
using HT = ct::TileGemmTraits<true,true,true,Row,Row,Row>;
using DT = ct::TileGemmUniversalTraits<true,true,true,false,Row,Row,Row>;
using Host = ct::GemmPipelineProblem<H,H,float,Shape,HT>;
using Base = ct::BaseGemmPipelineAgBgCrCompV3<Host>;
using Epi = ct::DefaultGemm2DEpilogue<ct::DefaultGemm2DEpilogueProblem<
    H,H,ct::tuple<>,float,H,ct::tuple<>,Row,ct::element_wise::PassThrough,
    Shape::kM,Shape::kN,true,true,32,32,16,false>>;

void run(const ct::UniversalGemmKernelArgs<>& args, hipStream_t stream)
{
    const auto loops = Part::GetLoopNum(args.K);
    const auto hot = Base::BlockHasHotloop(loops);
    const auto tail = Base::GetBlockLoopTailNum(loops);
    Base::TailHandler([&](auto h, auto t) {
        using Problem = ct::UniversalGemmPipelineProblem<H,H,float,Shape,DT,
            ct::GemmPipelineScheduler::Intrawave,h.value,t.value>;
        using Op = ct::GemmKernel<Part,ct::GemmPipelineAgBgCrCompV3<Problem>,Epi>;
        TORCH_CHECK(Op::IsSupportedArgument(args), "CK rejected size, stride or alignment");
        const ct::stream_config config{stream,false,0,0,1};
        return ct::launch_kernel(config, ct::make_kernel<1>(
            Op{}, Op::GridSize(args.M,args.N,1), Op::BlockSize(), 0, args));
    }, hot, tail);
}

torch::Tensor forward(const torch::Tensor& a, const torch::Tensor& b)
{
    TORCH_CHECK(a.is_cuda() && b.device()==a.device(), "need one HIP device");
    TORCH_CHECK(!a.requires_grad() && !b.requires_grad(), "inference only");
    TORCH_CHECK(a.dim()==2 && b.dim()==2 && a.size(1)==b.size(0), "incompatible matrices");
    TORCH_CHECK(a.scalar_type()==at::kHalf && b.scalar_type()==at::kHalf, "FP16 only");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() &&
                a.stride(0)==a.size(1) && b.stride(0)==b.size(1), "packed rows only");
    const c10::DeviceGuard guard(a.device());
    const auto m=a.size(0), n=b.size(1), k=a.size(1);
    // Conservative lab limits for 32-bit offsets. Verify the real path before widening.
    constexpr std::int64_t limit = std::numeric_limits<std::int32_t>::max()/2;
    TORCH_CHECK(m>0 && n>0 && k>0 && k<=limit && n<=limit &&
                m<=limit/k && k<=limit/n && m<=limit/n, "invalid or large problem");
    TORCH_CHECK(k%8==0 && n%8==0, "unaligned K or N");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(a.data_ptr())%16)==0 &&
                (reinterpret_cast<std::uintptr_t>(b.data_ptr())%16)==0, "unaligned base");
    const auto M=static_cast<ct::index_t>(m), N=static_cast<ct::index_t>(n);
    const auto K=static_cast<ct::index_t>(k);
    auto out = torch::empty({m,n},a.options());
    const ct::UniversalGemmKernelArgs<> args{
        {a.data_ptr()}, {b.data_ptr()}, {}, out.data_ptr(), M,N,K, {K},{N},{},N,1};
    run(args, c10::hip::getCurrentHIPStream(a.get_device()).stream());
    return out;
}
} // namespace rr

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("forward", &rr::forward, "CK FP16 row-major GEMM for inference");
}
