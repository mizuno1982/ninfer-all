#pragma once
#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

using Nvfp4Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

#ifdef NINFER_VOLTA_BUILD
// Quadpair-split-N form (nvfp4_volta_qpn_gemm.cuh), the fourth sibling of the q4/w8/fp8 QPN
// kernels. The tile height is mirrored here because dispatch is host code and cannot see the
// device header; the launcher static_asserts the two agree.
inline constexpr std::int32_t kNvfp4VoltaQpnRowsPerTile = 8;
inline constexpr std::int32_t kNvfp4VoltaQpnMaxTokens   = 32;

// Batch (contiguous-output, prepacked) route for tokens beyond the QPN2 precast band.
[[nodiscard]] bool nvfp4_volta_batch_supported(std::int32_t n, std::int32_t k,
                                               std::int32_t tokens) noexcept;
[[nodiscard]] std::size_t nvfp4_volta_batch_workspace_bytes(std::int32_t n, std::int32_t k,
                                                            std::int32_t max_tokens);
void launch_nvfp4_volta_batch(const Tensor&, const Weight&, Tensor&, WorkspaceArena&,
                              cudaStream_t);

// Small-T QPN2 decode route.
void launch_nvfp4_volta_qpn(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_nvfp4_volta_qpn_precast(const Tensor&, const Weight&, Tensor&, WorkspaceArena&,
                                    cudaStream_t);
void nvfp4_volta_qpn_cast_activation(const Tensor&, Tensor&, cudaStream_t);
[[nodiscard]] bool nvfp4_volta_qpn_precast_supported(std::int32_t n, std::int32_t k,
                                                     std::int32_t tokens) noexcept;
[[nodiscard]] std::size_t nvfp4_volta_qpn_precast_workspace_bytes(std::int32_t n, std::int32_t k,
                                                                  std::int32_t max_tokens);
[[nodiscard]] bool nvfp4_volta_qpn_supported(std::int32_t n, std::int32_t k,
                                             std::int32_t t) noexcept;
#endif // NINFER_VOLTA_BUILD

} // namespace ninfer::ops::detail
