// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// See ../NOTICE for the referenced CK example's attribution and MIT license.

// Fixed-shape CK Tile correctness lab. Input and reference come from multi_d.py.
// Compile in the target CK build, with the same flags as tile_example_gemm_multi_d.
#include "ck_tile/host.hpp"
#include "ck_tile/ops/epilogue/default_2d_multi_d_epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_multi_d_kernel.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace lab {
namespace ct = ck_tile;
constexpr int m = 128, n = 256, k = 32;
constexpr int b0 = m*k, d0 = b0 + n*k, d1 = d0 + m*n, end = d1 + m*n;
using F = ct::half_t;
using Row = ct::tensor_layout::gemm::RowMajor;
using Col = ct::tensor_layout::gemm::ColumnMajor;
using Shape = ct::TileGemmShape<ct::sequence<128,128,32>, ct::sequence<4,1,1>,
                                ct::sequence<32,64,32>>;
using Traits = ct::MmacTileGemmTraits<false,false,false,Row,Col,Row,2,1,1,4>;
using Problem = ct::MmacUniversalGemmPipelineProblem<F,F,float,Shape,Traits>;
using Pipe = ct::MmacGemmPipelineAGmemBGmemCRegV1<Problem,ct::MmacUniversalGemmPipelineAgBgCrPolicy>;
using Tail = ct::Default2DMultiDEpilogue<ct::Default2DMultiDEpilogueProblem<float,F,F,F>>;
using Op = ct::GemmMultiDKernel<ct::GemmTilePartitioner<Shape>,Pipe,Tail>;
static_assert(sizeof(F) == 2 && m % 128 == 0 && n % 128 == 0 && k == 32);
static_assert((b0 | d0 | d1 | end) % 8 == 0, "align panel starts");

void checked(hipError_t code)
{
    if(code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

struct Buffer {
    void* ptr = nullptr;
    explicit Buffer(std::size_t bytes) { checked(hipMalloc(&ptr, bytes)); }
    ~Buffer() { if(ptr) (void)hipFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void run(const char* input, const char* output)
{
    // No half arithmetic on the host. Each file stores little-endian 16-bit words.
    std::vector<std::uint16_t> src(end), dst(m*n);
    const auto in_bytes = src.size()*sizeof(F), out_bytes = dst.size()*sizeof(F);
    std::ifstream f(input, std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(src.data()), in_bytes) || f.peek() != EOF)
        throw std::runtime_error("missing input or wrong byte count");
    Buffer x(in_bytes), y(out_bytes);
    checked(hipMemcpy(x.ptr, src.data(), in_bytes, hipMemcpyHostToDevice));
    checked(hipMemset(y.ptr, 0xff, out_bytes)); // NaN exposes missed writes.
    const auto* a = static_cast<const F*>(x.ptr);
    const ct::GemmMultiDHostArgs host{a, a+b0, a+d0, a+d1, y.ptr, m,n,k, k,k,n,n,n};
    const auto args = Op::MakeKargs(host);
    constexpr dim3 block = Op::BlockSize();
    const auto grid = Op::GridSize(m,n);
    const ct::stream_config cfg{nullptr,false,0,0,1};
    // Untimed launch checks HIP errors internally and returns zero on success.
    ct::launch_kernel(cfg,
        ct::make_kernel<block.x,1>(Op{},grid,block,0,args));
    // Catch asynchronous errors before the test reads back the output.
    checked(hipStreamSynchronize(nullptr));
    checked(hipMemcpy(dst.data(), y.ptr, out_bytes, hipMemcpyDeviceToHost));
    // C11 exclusive creation prevents accidental reuse of output or input.
    std::FILE* file = std::fopen(output, "wbx");
    if(!file) throw std::runtime_error("output already exists or cannot be created");
    const auto written = std::fwrite(dst.data(), 1, out_bytes, file);
    const int closed = std::fclose(file);
    if(written != out_bytes || closed != 0) throw std::runtime_error("write failed");
    std::cout << "Wrote " << out_bytes << " bytes. Run multi_d.py --check next.\n";
}
} // namespace lab

int main(int argc, char** argv) try {
    if(argc != 3) throw std::runtime_error("usage: ck_multi_d_lab input.bin output.bin");
    lab::run(argv[1],argv[2]);
    return 0;
} catch(const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << '\n';
    return 1;
}
