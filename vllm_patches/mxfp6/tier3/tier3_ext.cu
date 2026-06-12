// SPDX-License-Identifier: Apache-2.0
// [mxfp6-patch] PrismaQuant MXFP6 Tier-3: SM121 grouped mixed block-scaled GEMM
// torch extension (A=MXFP8 e4m3 + ue8m0, B=MXFP6 e2m3 + ue8m0, D=BF16).
//
// One group per expert. Per-group problem sizes / pointers / SF layouts are
// filled ON DEVICE from the expert row offsets (no host sync), with every
// group's M padded to a multiple of 128 by the caller so that:
//   - per-group A rows are contiguous slices of the permuted activation,
//   - the globally-swizzled SFA (vLLM mxfp8_e4m3_quantize swizzled layout,
//     which equals CUTLASS Sm1xx SfKMajorAtom tiling) splits cleanly at
//     group boundaries,
//   - B needs NO repack: quark Pack_fp6 (4 codes -> 3 little-endian bytes,
//     k-major) is bit-identical to CUTLASS's dense 6-bit subbyte packing of
//     a ColumnMajor [N, K] f6 tensor (pinned by tier3_m2_check.py).
//
// Build: torch cpp_extension with nvcc -arch=sm_121a (see setup_tier3.py).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"

#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#if !defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) && !defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)
#error "tier3_ext requires CUTLASS_ARCH_MMA_SM120/121 support (compile with -arch=sm_121a)"
#endif

using namespace cute;

// Named namespace: nvcc's kernel-registration stub cannot reference
// __global__ symbols in an anonymous namespace ("_GLOBAL__N__ ambiguous").
namespace pq_tier3 {

using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;

using ElementA = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using LayoutATag = cutlass::layout::RowMajor;
constexpr int AlignmentA = 16;

using ElementB = cutlass::mx_float6_t<cutlass::float_e2m3_t>;
using LayoutBTag = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 128;

using ElementD = cutlass::bfloat16_t;
using ElementC = cutlass::bfloat16_t;
using LayoutCTag = cutlass::layout::RowMajor;
using LayoutDTag = cutlass::layout::RowMajor;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

using ElementAccumulator = float;
using ArchTag = cutlass::arch::Sm120;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;

using ThreadBlockShape = Shape<_128, _128, _128>;
using ClusterShape = Shape<_1, _1, _1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ThreadBlockShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutCTag *, AlignmentC,
    ElementD, LayoutDTag *, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto
  >::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutATag *, AlignmentA,
    ElementB, LayoutBTag *, AlignmentB,
    ElementAccumulator,
    ThreadBlockShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto
  >::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename Gemm::GemmKernel::InternalStrideA;
using StrideB = typename Gemm::GemmKernel::InternalStrideB;
using StrideC = typename Gemm::GemmKernel::InternalStrideC;
using StrideD = typename Gemm::GemmKernel::InternalStrideD;
using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA;
using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB;
using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
using ElementSF = typename Gemm::GemmKernel::CollectiveMainloop::ElementSF;

using ElemAPtr = typename Gemm::ElementA;
using ElemBPtr = typename Gemm::ElementB;
using ElemDPtr = typename Gemm::EpilogueOutputOp::ElementOutput;
using UnderlyingProblemShape = typename ProblemShape::UnderlyingProblemShape;

static_assert(cutlass::sizeof_bits<ElemAPtr>::value == 8, "A must be 8-bit");
static_assert(cutlass::sizeof_bits<ElemBPtr>::value == 6, "B must be 6-bit");

// Device-side argument-fill: one thread per expert group. All extents are
// multiples that keep sub-byte and SF-tile boundaries clean:
//   M_g % 128 == 0 (caller pads), K % 128 == 0, N % 128 == 0.
__global__ void fill_group_args_kernel(
    int num_experts, int N, int K,
    const int64_t *expert_row_offsets,   // [E+1] padded row offsets
    const uint8_t *A_base,               // e4m3 bytes, [M_pad, K]
    const uint8_t *SFA_base,             // swizzled ue8m0
    const uint8_t *B_base,               // quark-packed fp6, E * N*K*6/8 bytes
    const uint8_t *SFB_base,             // swizzled ue8m0, E * tilesN*tilesK*512
    const uint8_t *D_base,               // bf16 out, [M_pad, N]
    UnderlyingProblemShape *problem_sizes,
    const ElemAPtr **ptr_A, const ElemBPtr **ptr_B,
    const ElementSF **ptr_SFA, const ElementSF **ptr_SFB,
    const ElemDPtr **ptr_C, ElemDPtr **ptr_D,
    StrideA *stride_A, StrideB *stride_B,
    StrideC *stride_C, StrideD *stride_D,
    LayoutSFA *layout_SFA, LayoutSFB *layout_SFB) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= num_experts) {
    return;
  }
  int64_t row0 = expert_row_offsets[g];
  int M = static_cast<int>(expert_row_offsets[g + 1] - row0);

  problem_sizes[g] = {M, N, K};

  ptr_A[g] = reinterpret_cast<const ElemAPtr *>(A_base + row0 * K);
  // Global SFA is tiled (128 rows) x (128 cols) with K-tiles fastest; group
  // boundaries land on row-tile boundaries because M_g % 128 == 0.
  int64_t sfa_off = (row0 / 128) * (static_cast<int64_t>(K) / 128) * 512;
  ptr_SFA[g] = reinterpret_cast<const ElementSF *>(SFA_base + sfa_off);

  int64_t b_bytes_per_expert = static_cast<int64_t>(N) * K * 6 / 8;
  ptr_B[g] = reinterpret_cast<const ElemBPtr *>(B_base + g * b_bytes_per_expert);
  int64_t sfb_bytes_per_expert =
      (static_cast<int64_t>(N) / 128) * (static_cast<int64_t>(K) / 128) * 512;
  ptr_SFB[g] = reinterpret_cast<const ElementSF *>(SFB_base + g * sfb_bytes_per_expert);

  const ElemDPtr *d_group =
      reinterpret_cast<const ElemDPtr *>(D_base) + row0 * N;
  ptr_C[g] = d_group;  // beta == 0; C is never read
  ptr_D[g] = const_cast<ElemDPtr *>(d_group);

  stride_A[g] = cutlass::make_cute_packed_stride(StrideA{}, {M, K, 1});
  stride_B[g] = cutlass::make_cute_packed_stride(StrideB{}, {N, K, 1});
  stride_C[g] = cutlass::make_cute_packed_stride(StrideC{}, {M, N, 1});
  stride_D[g] = cutlass::make_cute_packed_stride(StrideD{}, {M, N, 1});
  layout_SFA[g] = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
      cute::make_shape(M, N, K, 1));
  layout_SFB[g] = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
      cute::make_shape(M, N, K, 1));
}

struct GroupArgBuffers {
  // One flat byte buffer carved into typed device arrays per call.
  static int64_t bytes(int num_experts) {
    int64_t per = sizeof(UnderlyingProblemShape) + 2 * sizeof(void *) * 3 +
                  sizeof(StrideA) + sizeof(StrideB) + sizeof(StrideC) +
                  sizeof(StrideD) + sizeof(LayoutSFA) + sizeof(LayoutSFB);
    // generous per-field alignment slack
    return num_experts * per + 16 * 12;
  }
};

template <typename T>
T *carve(uint8_t *&cursor, int n) {
  uintptr_t p = reinterpret_cast<uintptr_t>(cursor);
  p = (p + 15) & ~uintptr_t(15);
  T *out = reinterpret_cast<T *>(p);
  cursor = reinterpret_cast<uint8_t *>(p) + sizeof(T) * n;
  return out;
}

int64_t group_arg_buffer_bytes(int64_t num_experts) {
  return GroupArgBuffers::bytes(static_cast<int>(num_experts));
}

int64_t gemm_workspace_bytes(int64_t num_experts) {
  // Workspace depends on group count + SM count only (host shapes absent).
  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = 0;
  hw_info.sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  typename Gemm::Arguments args;
  args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
  args.problem_shape = {static_cast<int>(num_experts), nullptr, nullptr};
  args.hw_info = hw_info;
  return static_cast<int64_t>(Gemm::get_workspace_size(args));
}

void grouped_gemm_mxfp8_mxfp6_e2m3(
    torch::Tensor A,                  // [M_pad, K] float8_e4m3fn, contiguous
    torch::Tensor SFA,                // uint8, swizzled (vLLM/CUTLASS layout)
    torch::Tensor B_packed,           // uint8 [E, N, K*3/4] quark Pack_fp6
    torch::Tensor SFB,                // uint8 [E, tiles] swizzled
    torch::Tensor expert_row_offsets, // int64 [E+1], device, multiples of 128
    torch::Tensor D,                  // [M_pad, N] bfloat16 out
    torch::Tensor arg_buffer,         // uint8 scratch (group_arg_buffer_bytes)
    torch::Tensor workspace) {        // uint8 scratch (gemm_workspace_bytes)
  TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kFloat8_e4m3fn && A.is_contiguous());
  TORCH_CHECK(SFA.is_cuda() && SFA.dtype() == torch::kUInt8 && SFA.is_contiguous());
  TORCH_CHECK(B_packed.is_cuda() && B_packed.dtype() == torch::kUInt8 &&
              B_packed.is_contiguous() && B_packed.dim() == 3);
  TORCH_CHECK(SFB.is_cuda() && SFB.dtype() == torch::kUInt8 && SFB.is_contiguous());
  TORCH_CHECK(expert_row_offsets.is_cuda() &&
              expert_row_offsets.dtype() == torch::kInt64 &&
              expert_row_offsets.is_contiguous());
  TORCH_CHECK(D.is_cuda() && D.dtype() == torch::kBFloat16 && D.is_contiguous());
  TORCH_CHECK(arg_buffer.is_cuda() && arg_buffer.dtype() == torch::kUInt8);
  TORCH_CHECK(workspace.is_cuda() && workspace.dtype() == torch::kUInt8);

  int E = static_cast<int>(B_packed.size(0));
  int N = static_cast<int>(B_packed.size(1));
  int K = static_cast<int>(B_packed.size(2)) * 4 / 3;
  int64_t M_pad = A.size(0);
  TORCH_CHECK(A.size(1) == K, "A K mismatch");
  TORCH_CHECK(D.size(0) == M_pad && D.size(1) == N, "D shape mismatch");
  TORCH_CHECK(expert_row_offsets.size(0) == E + 1, "offsets must be [E+1]");
  TORCH_CHECK(K % 128 == 0 && N % 128 == 0,
              "tier3 requires N, K multiples of 128");
  TORCH_CHECK(M_pad % 128 == 0, "tier3 requires padded M multiple of 128");
  TORCH_CHECK(arg_buffer.numel() >= GroupArgBuffers::bytes(E),
              "arg_buffer too small");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  uint8_t *cursor = arg_buffer.data_ptr<uint8_t>();
  auto *problem_sizes = carve<UnderlyingProblemShape>(cursor, E);
  auto **ptr_A = carve<const ElemAPtr *>(cursor, E);
  auto **ptr_B = carve<const ElemBPtr *>(cursor, E);
  auto **ptr_SFA = carve<const ElementSF *>(cursor, E);
  auto **ptr_SFB = carve<const ElementSF *>(cursor, E);
  auto **ptr_C = carve<const ElemDPtr *>(cursor, E);
  auto **ptr_D = carve<ElemDPtr *>(cursor, E);
  auto *stride_A = carve<StrideA>(cursor, E);
  auto *stride_B = carve<StrideB>(cursor, E);
  auto *stride_C = carve<StrideC>(cursor, E);
  auto *stride_D = carve<StrideD>(cursor, E);
  auto *layout_SFA = carve<LayoutSFA>(cursor, E);
  auto *layout_SFB = carve<LayoutSFB>(cursor, E);

  int threads = 128;
  int blocks = (E + threads - 1) / threads;
  fill_group_args_kernel<<<blocks, threads, 0, stream>>>(
      E, N, K,
      expert_row_offsets.data_ptr<int64_t>(),
      reinterpret_cast<const uint8_t *>(A.data_ptr()),
      SFA.data_ptr<uint8_t>(),
      B_packed.data_ptr<uint8_t>(),
      SFB.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t *>(D.data_ptr()),
      problem_sizes, ptr_A, ptr_B, ptr_SFA, ptr_SFB, ptr_C, ptr_D,
      stride_A, stride_B, stride_C, stride_D, layout_SFA, layout_SFB);

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = A.get_device();
  static int sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
          hw_info.device_id);
  hw_info.sm_count = sm_count;

  typename Gemm::Arguments arguments;
  decltype(arguments.epilogue.thread) fusion_args;
  fusion_args.alpha = 1.0f;
  fusion_args.beta = 0.0f;
  fusion_args.alpha_ptr = nullptr;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha_ptr_array = nullptr;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dAlpha = {_0{}, _0{}, 0};
  fusion_args.dBeta = {_0{}, _0{}, 0};

  typename Gemm::GemmKernel::TileSchedulerArguments scheduler;

  arguments = typename Gemm::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {E, problem_sizes, nullptr},
      {ptr_A, stride_A, ptr_B, stride_B,
       ptr_SFA, layout_SFA, ptr_SFB, layout_SFB},
      {fusion_args, ptr_C, stride_C, ptr_D, stride_D},
      hw_info, scheduler};

  Gemm gemm;
  size_t ws_needed = Gemm::get_workspace_size(arguments);
  TORCH_CHECK(static_cast<size_t>(workspace.numel()) >= ws_needed,
              "workspace too small: need ", ws_needed);

  auto status = gemm.can_implement(arguments);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "tier3 grouped gemm cannot implement: ",
              cutlass::cutlassGetStatusString(status));
  status = gemm.initialize(arguments, workspace.data_ptr<uint8_t>(), stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess, "tier3 initialize failed: ",
              cutlass::cutlassGetStatusString(status));
  status = gemm.run(stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess, "tier3 run failed: ",
              cutlass::cutlassGetStatusString(status));
}

}  // namespace pq_tier3

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("grouped_gemm_mxfp8_mxfp6_e2m3",
        &pq_tier3::grouped_gemm_mxfp8_mxfp6_e2m3,
        "SM121 grouped block-scaled GEMM: MXFP8 x MXFP6(e2m3) -> BF16");
  m.def("group_arg_buffer_bytes", &pq_tier3::group_arg_buffer_bytes);
  m.def("gemm_workspace_bytes", &pq_tier3::gemm_workspace_bytes);
}
