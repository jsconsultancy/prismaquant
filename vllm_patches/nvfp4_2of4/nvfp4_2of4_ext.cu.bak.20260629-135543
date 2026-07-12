// SPDX-License-Identifier: Apache-2.0
// [nvfp4-2of4] PrismaQuant NVFP4 2:4-structured-sparse serving extension (GB10
// sm_121a). ONE torch extension exposing BOTH halves of milestone M2 so they
// share the exact same CUTLASS SparseConfig (== identical fill_layoutA /
// fill_layoutE / SF swizzle), which is the only way to guarantee the on-disk
// artifacts the exporter writes are the artifacts the serving GEMM consumes:
//
//   * compress_2of4(...)     -- M2a: dense (2:4-zero-masked) NVFP4 A  ->
//                               (A_comp, E) in the CUTLASS Sm120 sparse layout,
//                               via the CUTLASS StructuredSparseCompressor. This
//                               is the SERVED metadata (NOT the linear
//                               pack_2of4_metadata nibble twin).
//   * sparse_gemm_2of4(...)  -- M2b: the proven Sm120 2:4 NVFP4 block-scaled
//                               GEMM (mma.sp::ordered_metadata ... block_scale,
//                               m16n8k128), consuming (A_comp, E, SFA) + dense
//                               NVFP4 (B, SFB) -> BF16 D.
//   * layout_dims_2of4(...)  -- physical buffer extents (so Python sizes the
//                               on-disk tensors) + the SF logical/physical sizes.
//
// The CUTLASS type config below is copied verbatim from the PROVEN M1
// nvfp4bench/src/gemm_cutlass.cu `sps` namespace (relerr 0). ArchTag is Sm120
// even on sm_121 (sm_121a comes from the -gencode flag; CUTLASS dispatches via
// the SM120/121 macros).
//
// Build: torch cpp_extension, nvcc -gencode=arch=compute_121a,code=sm_121a,
// CUDA 13 (see setup_nvfp4_2of4.py).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/device_memory.h"
#include "cutlass/transform/kernel/sparse_gemm_compressor.hpp"
#include "cutlass/transform/device/transform_universal_adapter.hpp"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/reference/host/gett.hpp"
#include "cutlass/util/reference/host/tensor_fill.h"
#include <cmath>

#if !defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) && !defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)
#error "nvfp4_2of4_ext requires CUTLASS_ARCH_MMA_SM120/121 (compile with -gencode arch=compute_121a,code=sm_121a)"
#endif

namespace nvfp4_2of4 {

using namespace cute;

// ===========================================================================
// Shared element configuration (mirror gemm_cutlass.cu).
// ===========================================================================
using ElementA   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutATag = cutlass::layout::RowMajor;     // A: row-major M x K
using LayoutBTag = cutlass::layout::ColumnMajor;  // B: column-major (K x N, N-major)
using ElementC   = cutlass::bfloat16_t;
using ElementD   = cutlass::bfloat16_t;
using LayoutCTag = cutlass::layout::RowMajor;
using LayoutDTag = cutlass::layout::RowMajor;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
using ElementAccumulator = float;
using ElementCompute     = float;
using ArchTag            = cutlass::arch::Sm120;

// ===========================================================================
// SPARSE config  (example 80b: NVFP4 x NVFP4, 2:4 structured sparse on A).
// Verbatim from gemm_cutlass.cu `sps` namespace.
// ===========================================================================
constexpr int AlignmentA = 64;
constexpr int AlignmentB = 32;
using OperatorClass     = cutlass::arch::OpClassBlockScaledSparseTensorOp;
using KernelSchedule    = cutlass::gemm::KernelSparseTmaWarpSpecializedNvf4Sm120;
using ThreadBlockShape  = Shape<_128, _128, _256>;   // k256 tile (sparse k128 MMA)
using ClusterShape      = Shape<_1, _1, _1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ThreadBlockShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutCTag, AlignmentC,
    ElementD, LayoutDTag, AlignmentD,
    cutlass::epilogue::SparseTmaWarpSpecializedCooperativeSm120>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutATag, AlignmentA,
    ElementB, LayoutBTag, AlignmentB,
    ElementAccumulator, ThreadBlockShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    KernelSchedule>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA   = typename Gemm::GemmKernel::StrideA;
using LayoutA   = typename Gemm::GemmKernel::CollectiveMainloop::LayoutA;
using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFA;
using StrideB   = typename Gemm::GemmKernel::StrideB;
using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFB;
using StrideC   = typename Gemm::GemmKernel::StrideC;
using StrideD   = typename Gemm::GemmKernel::StrideD;
using LayoutE   = typename Gemm::GemmKernel::CollectiveMainloop::LayoutE;
using SparseConfig = typename Gemm::GemmKernel::CollectiveMainloop::SparseConfig;
using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

// ===========================================================================
// DENSE config (example 79b) -- used ONLY as a correctness oracle op to isolate
// quant/SF-swizzle/B-layout from the sparse compressor path. Verbatim from
// gemm_cutlass.cu `dns` namespace.
// ===========================================================================
namespace dns {
constexpr int AlignmentA = 32;
constexpr int AlignmentB = 32;
using OperatorClass    = cutlass::arch::OpClassBlockScaledTensorOp;
using ThreadBlockShape = Shape<_128, _128, _128>;
using ClusterShape     = Shape<_1, _1, _1>;
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ThreadBlockShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutCTag, AlignmentC,
    ElementD, LayoutDTag, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutATag, AlignmentA,
    ElementB, LayoutBTag, AlignmentB,
    ElementAccumulator, ThreadBlockShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using StrideA = typename Gemm::GemmKernel::StrideA;
using StrideB = typename Gemm::GemmKernel::StrideB;
using StrideC = typename Gemm::GemmKernel::StrideC;
using StrideD = typename Gemm::GemmKernel::StrideD;
using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFA;
using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFB;
}  // namespace dns

// Compressor types (mirror gemm_cutlass.cu).
using SparseCompUtil = cutlass::transform::kernel::StructuredSparseCompressorUtility<
    cute::Shape<int, int, int, int>, ElementA::DataType, LayoutATag, SparseConfig>;
using SparseCompKernel = cutlass::transform::kernel::StructuredSparseCompressor<
    cute::Shape<int, int, int, int>, ElementA::DataType, LayoutATag, SparseConfig,
    cutlass::arch::Sm120>;
using SparseCompressor = cutlass::transform::device::TransformUniversalAdapter<SparseCompKernel>;

using ElementAData = typename ElementA::DataType;        // float_e2m1_t (4-bit)
using ElementSF    = typename ElementA::ScaleFactorType; // float_e4m3_t (8-bit)

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
// SPARSE NVFP4 scale-vector size (logical elements per scale). The Sm120 SPARSE
// block-scaled config uses 32 (A is 2:4-compressed: 32 logical == 16 physical),
// unlike dense NVFP4 which uses 16. Pinned by probe of
// Gemm::...::Sm1xxBlkScaledConfig::SFVecSize.
static constexpr int SPARSE_SFVEC = 32;
static inline int sf_vec_size() { return SPARSE_SFVEC; }

// True (injective) materialized size of the swizzled SF buffer the GEMM
// addresses: roundup(MN,128) * roundup(K/SFVec, 4). cute::cosize() of
// tile_atom_to_shape_SF* under-counts this (collapses the broadcast mode) and
// silently aliases scales across groups -> use this instead.
static inline int64_t sf_buffer_numel(int64_t mn, int64_t K) {
  int64_t mnp = ((mn + 127) / 128) * 128;
  int64_t kg  = (((K / SPARSE_SFVEC) + 3) / 4) * 4;
  return mnp * kg;
}

// Physical extents for all served buffers, so Python can allocate exactly.
// Returns a Long tensor:
//   [0] A_comp_m_phys  [1] A_comp_k_phys (in ElementA units, i.e. fp4 codes)
//   [2] A_comp_bytes
//   [3] E_m_phys       [4] E_k_phys (in ElementE/uint8 units)
//   [5] E_bytes
//   [6] SFA_numel (filtered, uint8)   [7] SFB_numel (filtered, uint8)
torch::Tensor layout_dims_2of4(int64_t M, int64_t N, int64_t K) {
  auto problem  = make_shape(int(M), int(N), int(K), 1);
  auto stride_a = cutlass::make_cute_packed_stride(StrideA{}, {int(M), int(K), 1});
  SparseCompUtil cu(problem, stride_a);

  int64_t am = cu.get_tensorA_m_physical();
  int64_t ak = cu.get_tensorA_k_physical();           // in ElementA (fp4) units
  int64_t a_bytes = (int64_t)cu.get_compressed_tensor_A_bytes();
  int64_t em = cu.get_metadata_m_physical();
  int64_t ek = cu.get_metadata_k_physical();          // in uint8 units
  int64_t e_bytes = (int64_t)cu.get_tensor_E_bytes();

  // SF buffers must span the FULL injective swizzled footprint
  // roundup(MN,128)*roundup(K/16,4). cute::cosize() under-counts by 2x (it
  // collapses the broadcast mode) -> aliased scales. Matches vLLM scaled_fp4.
  int64_t sfa_numel = sf_buffer_numel(M, K);   // SFA row dim = M
  int64_t sfb_numel = sf_buffer_numel(N, K);   // SFB row dim = N

  auto out = torch::empty({8}, torch::dtype(torch::kInt64));
  auto* p = out.data_ptr<int64_t>();
  p[0]=am; p[1]=ak; p[2]=a_bytes; p[3]=em; p[4]=ek; p[5]=e_bytes;
  p[6]=sfa_numel; p[7]=sfb_numel;
  return out;
}

// ---------------------------------------------------------------------------
// M2a: compress a dense (2:4-zero-masked) NVFP4 A into (A_comp, E).
//
// A_dense_fp4: uint8 [M, K/2] row-major, 2 fp4 codes/byte (low nibble = even
//   column). It MUST already be 2:4-pruned along K (every contiguous group of
//   4 fp4 codes has exactly 2 zeros) -- the compressor reads the existing
//   structural zeros. Returns (A_comp uint8 [A_comp_bytes], E uint8 [E_bytes]).
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> compress_2of4(torch::Tensor A_dense_fp4, int64_t M, int64_t K) {
  TORCH_CHECK(A_dense_fp4.is_cuda(), "A_dense_fp4 must be CUDA");
  TORCH_CHECK(A_dense_fp4.dtype() == torch::kUInt8, "A_dense_fp4 must be uint8");
  TORCH_CHECK(A_dense_fp4.is_contiguous(), "A_dense_fp4 must be contiguous");
  TORCH_CHECK(K % 2 == 0, "K must be even");
  TORCH_CHECK(A_dense_fp4.numel() == M * (K / 2),
              "A_dense_fp4 numel mismatch: got ", A_dense_fp4.numel(),
              " expected ", M * (K / 2));

  // N is irrelevant to compression but the problem shape wants a value; the
  // compressor only uses M, K. Use N=128 as a safe placeholder.
  int N = 128;
  auto problem  = make_shape(int(M), N, int(K), 1);
  auto stride_a = cutlass::make_cute_packed_stride(StrideA{}, {int(M), int(K), 1});

  SparseCompUtil cu(problem, stride_a);
  int am = cu.get_tensorA_m_physical();
  int ak = cu.get_tensorA_k_physical();
  int em = cu.get_metadata_m_physical();
  int ek = cu.get_metadata_k_physical();

  // Compressed outputs (device).
  cutlass::device_memory::allocation<ElementAData> a_comp(size_t(am) * ak);
  cutlass::device_memory::allocation<uint8_t>      e(size_t(em) * ek);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  cutlass::KernelHardwareInfo hw;
  hw.device_id = A_dense_fp4.get_device();
  hw.sm_count  = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw.device_id);

  // The compressor reads the dense A in-place from the supplied device buffer.
  const auto* a_dense_ptr = reinterpret_cast<const ElementAData*>(A_dense_fp4.data_ptr<uint8_t>());

  typename SparseCompressor::Arguments cargs{
      {int(M), N, int(K), 1},
      {const_cast<ElementAData*>(a_dense_ptr), stride_a, a_comp.get(), e.get()},
      {hw}};
  SparseCompressor comp;
  size_t cws = SparseCompressor::get_workspace_size(cargs);
  cutlass::device_memory::allocation<uint8_t> cwsbuf(cws);
  TORCH_CHECK(comp.can_implement(cargs) == cutlass::Status::kSuccess,
              "sparse compressor can_implement failed");
  TORCH_CHECK(comp.initialize(cargs, cwsbuf.get(), stream) == cutlass::Status::kSuccess,
              "sparse compressor initialize failed");
  TORCH_CHECK(comp.run(stream) == cutlass::Status::kSuccess,
              "sparse compressor run failed");

  // Copy device outputs into torch tensors (uint8) for serialization.
  int64_t a_bytes = (int64_t)cu.get_compressed_tensor_A_bytes();
  int64_t e_bytes = (int64_t)cu.get_tensor_E_bytes();
  auto opts = torch::dtype(torch::kUInt8).device(A_dense_fp4.device());
  auto A_comp_t = torch::empty({a_bytes}, opts);
  auto E_t      = torch::empty({e_bytes}, opts);
  C10_CUDA_CHECK(cudaMemcpyAsync(A_comp_t.data_ptr<uint8_t>(), a_comp.get(),
                                 a_bytes, cudaMemcpyDeviceToDevice, stream));
  C10_CUDA_CHECK(cudaMemcpyAsync(E_t.data_ptr<uint8_t>(), e.get(),
                                 e_bytes, cudaMemcpyDeviceToDevice, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return {A_comp_t, E_t};
}

// ---------------------------------------------------------------------------
// M2b: the sparse 2:4 NVFP4 block-scaled GEMM.
//   A_comp : uint8 [A_comp_bytes]   (fp4 codes, fill_layoutA)
//   E      : uint8 [E_bytes]        (metadata, fill_layoutE)
//   SFA    : uint8 [sfa_numel]      (e4m3 per-16, Sm1xx swizzle)
//   B      : uint8 [N, K/2]         (dense NVFP4, column-major K x N == row-major N x K)
//   SFB    : uint8 [sfb_numel]      (e4m3 per-16, Sm1xx swizzle)
//   -> D   : bf16 [M, N]
// ---------------------------------------------------------------------------
torch::Tensor sparse_gemm_2of4(torch::Tensor A_comp, torch::Tensor E,
                               torch::Tensor SFA, torch::Tensor B,
                               torch::Tensor SFB,
                               int64_t M, int64_t N, int64_t K) {
  TORCH_CHECK(A_comp.is_cuda() && A_comp.dtype()==torch::kUInt8 && A_comp.is_contiguous());
  TORCH_CHECK(E.is_cuda()      && E.dtype()==torch::kUInt8      && E.is_contiguous());
  TORCH_CHECK(SFA.is_cuda()    && SFA.dtype()==torch::kUInt8    && SFA.is_contiguous());
  TORCH_CHECK(B.is_cuda()      && B.dtype()==torch::kUInt8      && B.is_contiguous());
  TORCH_CHECK(SFB.is_cuda()    && SFB.dtype()==torch::kUInt8    && SFB.is_contiguous());
  TORCH_CHECK(B.numel() == N * (K/2), "B numel mismatch: got ", B.numel(),
              " expected ", N*(K/2));

  auto problem = make_shape(int(M), int(N), int(K), 1);

  auto layout_a   = SparseConfig::fill_layoutA(problem);
  auto layout_e   = SparseConfig::fill_layoutE(problem);
  auto stride_b   = cutlass::make_cute_packed_stride(StrideB{}, {int(N), int(K), 1});
  auto stride_c   = cutlass::make_cute_packed_stride(StrideC{}, {int(M), int(N), 1});
  auto stride_d   = cutlass::make_cute_packed_stride(StrideD{}, {int(M), int(N), 1});
  auto layout_sfa = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(problem);
  auto layout_sfb = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(problem);

  auto opts_d = torch::dtype(torch::kBFloat16).device(A_comp.device());
  auto D = torch::empty({M, N}, opts_d);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const auto* a_comp_ptr = reinterpret_cast<const ElementAData*>(A_comp.data_ptr<uint8_t>());
  const auto* e_ptr      = E.data_ptr<uint8_t>();
  const auto* sfa_ptr    = reinterpret_cast<const ElementSF*>(SFA.data_ptr<uint8_t>());
  const auto* b_ptr      = reinterpret_cast<const ElementB::DataType*>(B.data_ptr<uint8_t>());
  const auto* sfb_ptr    = reinterpret_cast<const ElementSF*>(SFB.data_ptr<uint8_t>());
  auto*       d_ptr      = reinterpret_cast<ElementD*>(D.data_ptr());

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {int(M), int(N), int(K), 1},
      { a_comp_ptr, layout_a,
        b_ptr,      stride_b,
        e_ptr,      layout_e,
        sfa_ptr,    layout_sfa,
        sfb_ptr,    layout_sfb },
      {{1.0f, 0.0f}, (const ElementC*)nullptr, stride_c, d_ptr, stride_d}};

  Gemm gemm;
  cutlass::Status s = gemm.can_implement(args);
  TORCH_CHECK(s == cutlass::Status::kSuccess,
              "sparse gemm can_implement: ", cutlass::cutlassGetStatusString(s));
  size_t ws = Gemm::get_workspace_size(args);
  cutlass::device_memory::allocation<uint8_t> wsbuf(ws);
  s = gemm.initialize(args, wsbuf.get(), stream);
  TORCH_CHECK(s == cutlass::Status::kSuccess,
              "sparse gemm initialize: ", cutlass::cutlassGetStatusString(s));
  s = gemm.run(stream);
  TORCH_CHECK(s == cutlass::Status::kSuccess,
              "sparse gemm run: ", cutlass::cutlassGetStatusString(s));
  return D;
}

int64_t sf_vec_size_py() { return sf_vec_size(); }

// ---------------------------------------------------------------------------
// Sparse selfcheck, EXACT port of nvfp4bench gemm_cutlass.cu selfcheck_sparse:
// CUTLASS-filled A (masked by structure_sparse_zero_mask_fill) + compressor +
// sparse GEMM, compared to the host block-scaled oracle on the decompressed A.
// Proves THIS TU's sparse GEMM type config is correct (expect relerr ~0).
// Returns max_rel_err (BF16).
// ---------------------------------------------------------------------------
double sparse_selfcheck(int64_t M_, int64_t N_, int64_t K_) {
  using cutlass::HostTensor;
  using PV = cutlass::layout::PackedVectorLayout;
  int M=int(M_), N=int(N_), K=int(K_);
  auto problem = make_shape(M, N, K, 1);
  auto stride_a = cutlass::make_cute_packed_stride(StrideA{}, {M, K, 1});

  SparseCompUtil cu(problem, stride_a);
  int am=cu.get_tensorA_m_physical(), ak=cu.get_tensorA_k_physical();
  int em=cu.get_metadata_m_physical(), ek=cu.get_metadata_k_physical();

  auto layout_a   = SparseConfig::fill_layoutA(problem);
  auto layout_e   = SparseConfig::fill_layoutE(problem);
  auto stride_b   = cutlass::make_cute_packed_stride(StrideB{}, {N, K, 1});
  auto stride_c   = cutlass::make_cute_packed_stride(StrideC{}, {M, N, 1});
  auto stride_d   = cutlass::make_cute_packed_stride(StrideD{}, {M, N, 1});
  auto layout_sfa = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(problem);
  auto layout_sfb = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(problem);

  HostTensor<ElementAData, PV> hA;            hA.reset(cutlass::make_Coord(size_t(M)*K));
  cutlass::reference::host::TensorFillRandomUniform(hA.host_view(), 0xABCD+2020, 2,-2,0);
  cu.structure_sparse_zero_mask_fill(hA.host_data(), 0xABCD+2021);
  hA.sync_device();

  cutlass::device_memory::allocation<ElementAData> a_comp(size_t(am)*ak);
  cutlass::device_memory::allocation<uint8_t>      e(size_t(em)*ek);
  {
    cutlass::KernelHardwareInfo hw; hw.device_id=0;
    hw.sm_count=cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
    typename SparseCompressor::Arguments cargs{{M,N,K,1},{hA.device_data(),stride_a,a_comp.get(),e.get()},{hw}};
    SparseCompressor comp;
    cutlass::device_memory::allocation<uint8_t> cwsbuf(SparseCompressor::get_workspace_size(cargs));
    TORCH_CHECK(comp.can_implement(cargs)==cutlass::Status::kSuccess,"selfchk comp can_impl");
    TORCH_CHECK(comp.initialize(cargs,cwsbuf.get())==cutlass::Status::kSuccess,"selfchk comp init");
    TORCH_CHECK(comp.run()==cutlass::Status::kSuccess,"selfchk comp run");
    cudaDeviceSynchronize();
  }

  HostTensor<ElementSF, PV> hSFA;  hSFA.reset(cutlass::make_Coord(size_t(size(filter_zeros(layout_sfa)))));
  HostTensor<ElementB::DataType, PV> hB;  hB.reset(cutlass::make_Coord(size_t(N)*K));
  HostTensor<ElementSF, PV> hSFB;  hSFB.reset(cutlass::make_Coord(size_t(size(filter_zeros(layout_sfb)))));
  HostTensor<ElementC, PV> hC;     hC.reset(cutlass::make_Coord(size_t(M)*N));
  HostTensor<ElementD, PV> hD;     hD.reset(cutlass::make_Coord(size_t(M)*N));
  cutlass::reference::host::TensorFillRandomUniform(hB.host_view(),  0xABCD+2022,2,-2,0);
  cutlass::reference::host::TensorFillRandomUniform(hSFA.host_view(),0xABCD+2024,4, 1,0);
  cutlass::reference::host::TensorFillRandomUniform(hSFB.host_view(),0xABCD+2025,4, 1,0);
  cutlass::reference::host::TensorFillRandomUniform(hC.host_view(),  0xABCD+2023,2,-2,0);
  hB.sync_device(); hSFA.sync_device(); hSFB.sync_device(); hC.sync_device();

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {M,N,K,1},
      { a_comp.get(), layout_a, hB.device_data(), stride_b, e.get(), layout_e,
        hSFA.device_data(), layout_sfa, hSFB.device_data(), layout_sfb },
      {{1.0f,0.0f}, hC.device_data(), stride_c, hD.device_data(), stride_d}};
  Gemm gemm;
  TORCH_CHECK(gemm.can_implement(args)==cutlass::Status::kSuccess,"selfchk gemm can_impl");
  cutlass::device_memory::allocation<uint8_t> ws(Gemm::get_workspace_size(args));
  TORCH_CHECK(gemm.initialize(args,ws.get())==cutlass::Status::kSuccess,"selfchk gemm init");
  TORCH_CHECK(gemm.run()==cutlass::Status::kSuccess,"selfchk gemm run");
  cudaDeviceSynchronize(); hD.sync_host();

  // Host oracle on the decompressed (zero-masked) A.
  auto la=make_layout(make_shape(M,K,1),stride_a);
  auto lb=make_layout(make_shape(N,K,1),stride_b);
  auto lc=make_layout(make_shape(M,N,1),stride_c);
  auto ld=make_layout(make_shape(M,N,1),stride_d);
  HostTensor<ElementD, PV> hRef; hRef.reset(cutlass::make_Coord(size_t(M)*N));
  auto tA=make_tensor(cute::recast_ptr<ElementAData>(hA.host_data()),la);
  auto tB=make_tensor(cute::recast_ptr<ElementB::DataType>(hB.host_data()),lb);
  auto tSFA=make_tensor(hSFA.host_data(),layout_sfa);
  auto tSFB=make_tensor(hSFB.host_data(),layout_sfb);
  auto tC=make_tensor(cute::recast_ptr<ElementC>(hC.host_data()),lc);
  auto tD=make_tensor(cute::recast_ptr<ElementD>(hRef.host_data()),ld);
  cutlass::reference::host::GettBlockScalingMainloopParams<ElementAccumulator,
      decltype(tA),decltype(tSFA),decltype(tB),decltype(tSFB)> mlp{tA,tSFA,tB,tSFB};
  cutlass::reference::host::GettEpilogueParams<ElementAccumulator,ElementAccumulator,
      ElementAccumulator,ElementCompute,decltype(tC),decltype(tD)> elp;
  elp.alpha=1.0f; elp.beta=0.0f; elp.C=tC; elp.D=tD;
  cutlass::reference::host::Gemm3x(mlp,elp);

  double worst=0.0;
  for (size_t i=0;i<size_t(M)*N;++i){
    double r=float(hRef.host_data()[i]), g=float(hD.host_data()[i]);
    double e2=std::fabs(g-r)/std::max(1e-3,std::fabs(r)); if(e2>worst)worst=e2;
  }
  return worst;
}

// ---------------------------------------------------------------------------
// DENSE NVFP4 GEMM oracle:  A_codes[M,K/2] x B_codes[N,K/2] -> D[M,N] bf16.
// Same Sm1xx SF config as the sparse path, so SFA/SFB from quantize_nvfp4
// (is_a=True / is_a=False) apply unchanged. Diagnostic only.
// ---------------------------------------------------------------------------
torch::Tensor dense_gemm_nvfp4(torch::Tensor A_codes, torch::Tensor SFA,
                               torch::Tensor B_codes, torch::Tensor SFB,
                               int64_t M, int64_t N, int64_t K) {
  TORCH_CHECK(A_codes.is_cuda() && A_codes.dtype()==torch::kUInt8 && A_codes.is_contiguous());
  TORCH_CHECK(B_codes.is_cuda() && B_codes.dtype()==torch::kUInt8 && B_codes.is_contiguous());
  TORCH_CHECK(A_codes.numel()==M*(K/2), "A_codes numel");
  TORCH_CHECK(B_codes.numel()==N*(K/2), "B_codes numel");
  auto problem = make_shape(int(M), int(N), int(K), 1);
  auto stride_a = cutlass::make_cute_packed_stride(dns::StrideA{}, {int(M), int(K), 1});
  auto stride_b = cutlass::make_cute_packed_stride(dns::StrideB{}, {int(N), int(K), 1});
  auto stride_c = cutlass::make_cute_packed_stride(dns::StrideC{}, {int(M), int(N), 1});
  auto stride_d = cutlass::make_cute_packed_stride(dns::StrideD{}, {int(M), int(N), 1});
  auto layout_sfa = dns::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(problem);
  auto layout_sfb = dns::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(problem);

  auto D = torch::empty({M, N}, torch::dtype(torch::kBFloat16).device(A_codes.device()));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const auto* a_ptr  = reinterpret_cast<const ElementAData*>(A_codes.data_ptr<uint8_t>());
  const auto* b_ptr  = reinterpret_cast<const ElementB::DataType*>(B_codes.data_ptr<uint8_t>());
  const auto* sfa_p  = reinterpret_cast<const ElementSF*>(SFA.data_ptr<uint8_t>());
  const auto* sfb_p  = reinterpret_cast<const ElementSF*>(SFB.data_ptr<uint8_t>());
  auto*       d_ptr  = reinterpret_cast<ElementD*>(D.data_ptr());

  typename dns::Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {int(M), int(N), int(K), 1},
      {a_ptr, stride_a, b_ptr, stride_b, sfa_p, layout_sfa, sfb_p, layout_sfb},
      {{1.0f, 0.0f}, (const ElementC*)nullptr, stride_c, d_ptr, stride_d}};
  dns::Gemm gemm;
  cutlass::Status s = gemm.can_implement(args);
  TORCH_CHECK(s==cutlass::Status::kSuccess, "dense can_implement: ", cutlass::cutlassGetStatusString(s));
  cutlass::device_memory::allocation<uint8_t> ws(dns::Gemm::get_workspace_size(args));
  s = gemm.initialize(args, ws.get(), stream);
  TORCH_CHECK(s==cutlass::Status::kSuccess, "dense initialize: ", cutlass::cutlassGetStatusString(s));
  s = gemm.run(stream);
  TORCH_CHECK(s==cutlass::Status::kSuccess, "dense run: ", cutlass::cutlassGetStatusString(s));
  return D;
}

// ===========================================================================
// Quantization helpers (device). These produce operands in EXACTLY the layouts
// the GEMM consumes: fp4 codes in natural row-major (K/2 bytes/row), and SF in
// the CUTLASS swizzled layout (written through the cute layout functor). Doing
// this in the same TU as the GEMM is what guarantees the served SF swizzle is
// the one the GEMM reads -- the M2a/M2b layout contract is closed by
// construction, not by trusting an external swizzle.
// ===========================================================================

// fp4 e2m1 signed grid (index = 4-bit code). Matches CUTLASS float_e2m1_t.
__device__ __forceinline__ float fp4_decode(int code) {
  // code: bit3 sign, bits[2:0] magnitude index into {0,.5,1,1.5,2,3,4,6}
  const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  float v = mag[code & 0x7];
  return (code & 0x8) ? -v : v;
}
__device__ __forceinline__ int fp4_encode(float x) {
  const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  int sign = (x < 0.f) ? 0x8 : 0x0;
  float a = fabsf(x);
  int best = 0; float bestd = 1e30f;
  for (int i = 0; i < 8; ++i) { float d = fabsf(a - mag[i]); if (d < bestd) { bestd = d; best = i; } }
  return sign | best;
}
// The NVFP4 per-16 scale factor is CUTLASS float_ue4m3_t (UNSIGNED e4m3). We
// round the float scale through CUTLASS's own conversion so the stored bits are
// exactly what the GEMM decodes:  ElementSF(scale)  and  float(sf).
__device__ __forceinline__ float ue4m3_round(float x) {
  return float(ElementSF(x));
}

constexpr float FP4_MAX = 6.0f;
constexpr int SF_VEC = SPARSE_SFVEC;   // 32 (sparse scale-vector size)

// One thread per (row, group-of-16). PRUNE toggles 2:4 magnitude pruning (per
// contiguous 4 along K) before the per-16 NVFP4 quant of survivors. The SF
// layout is rebuilt inside the kernel from (rows,K) with the SAME config the
// GEMM uses, so the swizzled write lands exactly where the GEMM reads.
template <bool PRUNE, bool IS_A>
__global__ void quant_nvfp4_sf_kernel(
    const __nv_bfloat16* __restrict__ W, int rows, int N_or_M, int K,
    uint8_t* __restrict__ codes, uint8_t* __restrict__ sf_base)
{
  int row = blockIdx.x * blockDim.x + threadIdx.x;   // one thread per row
  if (row >= rows) return;
  // The SPARSE NVFP4 block-scaled MMA uses SFVecSize = SF_VEC (32) logical
  // elements per scale (A is 2:4-compressed, so 32 logical == 16 physical). The
  // scale group is therefore 32 elements, NOT 16. (Dense NVFP4 uses 16.)
  const int VEC = SF_VEC;
  int sf_groups = K / VEC;

  // SF layout identical to the GEMM's (tile_atom_to_shape_SF{A,B} use (M/N, K)).
  auto layout_sf = IS_A
      ? Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(make_shape(rows, N_or_M, K, 1))
      : Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_shape(N_or_M, rows, K, 1));
  auto tSF = make_tensor(make_gmem_ptr(reinterpret_cast<ElementSF*>(sf_base)), layout_sf);

  const __nv_bfloat16* wrow = W + (size_t)row * K;
  for (int g = 0; g < sf_groups; ++g) {
    int base = g * VEC;
    float vals[SF_VEC];
    for (int i = 0; i < VEC; ++i) vals[i] = __bfloat162float(wrow[base + i]);

    // 2:4 prune at the compressor's granularity: LogicalElemsAPerChunk=8 (= 4
    // fp4 PAIRS); per chunk-of-8 keep the 2 highest-|.| PAIRS, zero the other 2
    // (whole-pair, ElemsARawPerElementAMmaRaw=2). A 32-elem SF group = 4 chunks.
    if (PRUNE) {
      for (int ch = 0; ch < VEC/8; ++ch) {
        int o = ch * 8;
        float pm[4];
        for (int p = 0; p < 4; ++p)
          pm[p] = fabsf(vals[o+2*p]) + fabsf(vals[o+2*p+1]);
        int s0=0; for (int p=1;p<4;++p) if (pm[p]<pm[s0]) s0=p;
        int s1=-1; for (int p=0;p<4;++p){ if(p==s0)continue; if(s1<0||pm[p]<pm[s1]) s1=p; }
        vals[o+2*s0]=0.f; vals[o+2*s0+1]=0.f;
        vals[o+2*s1]=0.f; vals[o+2*s1+1]=0.f;
      }
    }

    // Per-VEC NVFP4 scale: amax/6 rounded to ue4m3 (the SF element type).
    float amax = 0.f;
    for (int i = 0; i < VEC; ++i) amax = fmaxf(amax, fabsf(vals[i]));
    float scale = ue4m3_round(amax / FP4_MAX);
    if (scale <= 0.f) scale = ue4m3_round(1.0f / 256.0f);
    // SF layout indexed by ELEMENT index along K (VEC consecutive elements share
    // one slot via a stride-0 broadcast). Write at the group's first element.
    tSF(row, base, 0) = ElementSF(scale);

    // Quantize to fp4 codes, pack 2/byte (low nibble = even col).
    for (int i = 0; i < VEC; i += 2) {
      int c_lo = fp4_encode(vals[i]   / scale);
      int c_hi = fp4_encode(vals[i+1] / scale);
      int col = base + i;
      codes[(size_t)row * (K/2) + col/2] = (uint8_t)((c_hi << 4) | (c_lo & 0xF));
    }
  }  // for g
}

// Decode NVFP4 (codes [rows,K/2] + swizzled SF) back to dense BF16 [rows,K].
// Reads SF through the SAME CuTe layout the GEMM uses -> a reference built from
// this is exactly the values the GEMM consumed (no Python de-swizzle needed).
template <bool IS_A>
__global__ void dequant_nvfp4_sf_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sf_base,
    int rows, int N_or_M, int K, __nv_bfloat16* __restrict__ out)
{
  int row = blockIdx.x * blockDim.x + threadIdx.x;   // one thread per row
  if (row >= rows) return;
  const int VEC = SF_VEC;                    // 32 (sparse scale-vector size)
  int sf_groups = K / VEC;

  auto layout_sf = IS_A
      ? Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(make_shape(rows, N_or_M, K, 1))
      : Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_shape(N_or_M, rows, K, 1));
  auto tSF = make_tensor(make_gmem_ptr(reinterpret_cast<const ElementSF*>(sf_base)), layout_sf);
  for (int g = 0; g < sf_groups; ++g) {
    int base = g * VEC;
    float scale = float(tSF(row, base, 0));   // SF indexed by element index along K
    for (int i = 0; i < VEC; i += 2) {
      uint8_t byte = codes[(size_t)row * (K/2) + (base + i)/2];
      int c_lo = byte & 0xF;
      int c_hi = (byte >> 4) & 0xF;
      out[(size_t)row * K + base + i]     = __float2bfloat16(fp4_decode(c_lo) * scale);
      out[(size_t)row * K + base + i + 1] = __float2bfloat16(fp4_decode(c_hi) * scale);
    }
  }
}

torch::Tensor dequant_nvfp4(torch::Tensor codes, torch::Tensor sf,
                            int64_t rows, int64_t mn_other, int64_t K, bool is_a) {
  TORCH_CHECK(codes.is_cuda() && codes.dtype()==torch::kUInt8 && codes.is_contiguous());
  TORCH_CHECK(sf.is_cuda() && sf.dtype()==torch::kUInt8 && sf.is_contiguous());
  TORCH_CHECK(codes.numel() == rows * (K/2), "codes numel mismatch");
  auto out = torch::empty({rows, K}, torch::dtype(torch::kBFloat16).device(codes.device()));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int blk = 128; int grd = (int(rows) + blk - 1) / blk;   // one thread per row
  if (is_a)
    dequant_nvfp4_sf_kernel<true><<<grd,blk,0,stream>>>(
        codes.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), int(rows), int(mn_other), int(K),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  else
    dequant_nvfp4_sf_kernel<false><<<grd,blk,0,stream>>>(
        codes.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), int(rows), int(mn_other), int(K),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_CHECK(cudaGetLastError());
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

// Quantize a dense BF16 weight [rows, K] to NVFP4 (codes [rows,K/2], SF swizzled).
// is_a selects the SFA vs SFB swizzle (they differ only in which problem dim is
// the "MN" dim; for square SF atoms they coincide, but keep them distinct).
// prune toggles 2:4 magnitude pruning along K.
std::vector<torch::Tensor> quantize_nvfp4(torch::Tensor W, int64_t mn_other,
                                          bool is_a, bool prune) {
  TORCH_CHECK(W.is_cuda() && W.dtype()==torch::kBFloat16 && W.is_contiguous());
  TORCH_CHECK(W.dim()==2, "W must be 2D [rows, K]");
  int rows = W.size(0), K = W.size(1);
  TORCH_CHECK(K % SF_VEC == 0, "K must be a multiple of the sparse SF vec (32)");

  // Injective swizzled footprint (see sf_buffer_numel). SF row dim = rows.
  int64_t sf_numel = sf_buffer_numel(rows, K);

  auto opts8 = torch::dtype(torch::kUInt8).device(W.device());
  auto codes = torch::zeros({rows, K/2}, opts8);
  auto sf    = torch::zeros({sf_numel}, opts8);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int blk = 128; int grd = (rows + blk - 1) / blk;   // one thread per row
  if (is_a) {
    if (prune)
      quant_nvfp4_sf_kernel<true,true><<<grd,blk,0,stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), rows, int(mn_other), K,
          codes.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>());
    else
      quant_nvfp4_sf_kernel<false,true><<<grd,blk,0,stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), rows, int(mn_other), K,
          codes.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>());
  } else {
    if (prune)
      quant_nvfp4_sf_kernel<true,false><<<grd,blk,0,stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), rows, int(mn_other), K,
          codes.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>());
    else
      quant_nvfp4_sf_kernel<false,false><<<grd,blk,0,stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), rows, int(mn_other), K,
          codes.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>());
  }
  C10_CUDA_CHECK(cudaGetLastError());
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return {codes, sf};
}

}  // namespace nvfp4_2of4

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("layout_dims_2of4", &nvfp4_2of4::layout_dims_2of4,
        "Physical extents for the 2:4 NVFP4 served buffers");
  m.def("compress_2of4", &nvfp4_2of4::compress_2of4,
        "M2a: dense 2:4-masked NVFP4 A -> (A_comp, E) in CUTLASS Sm120 layout");
  m.def("sparse_gemm_2of4", &nvfp4_2of4::sparse_gemm_2of4,
        "M2b: Sm120 2:4 NVFP4 block-scaled GEMM (A_comp,E,SFA)x(B,SFB)->BF16 D");
  m.def("sf_vec_size", &nvfp4_2of4::sf_vec_size_py, "scale-factor vector size (16)");
  m.def("quantize_nvfp4", &nvfp4_2of4::quantize_nvfp4,
        "BF16 [rows,K] -> (fp4 codes [rows,K/2], SF swizzled); is_a/prune flags");
  m.def("dequant_nvfp4", &nvfp4_2of4::dequant_nvfp4,
        "(fp4 codes, SF swizzled) -> dense BF16 [rows,K] (reads SF via GEMM layout)");
  m.def("dense_gemm_nvfp4", &nvfp4_2of4::dense_gemm_nvfp4,
        "DIAG: dense NVFP4 GEMM A_codes x B_codes -> BF16 D (same SF config)");
  m.def("sparse_selfcheck", &nvfp4_2of4::sparse_selfcheck,
        "DIAG: M1-identical sparse selfcheck -> max rel err (expect ~0)");
}
