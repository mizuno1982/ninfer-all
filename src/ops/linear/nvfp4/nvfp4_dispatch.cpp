#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/common/device_tier.h"
#include "ops/linear/common/route_table.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_dispatch_unified.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {
const std::array kShapes{&kNvfp4N14336K5120, &kNvfp4N16384K5120, &kNvfp4N34816K5120,
                         &kNvfp4N5120K6144, &kNvfp4N5120K17408};

const Nvfp4LinearShape& resolve_shape(std::int32_t n, std::int32_t k, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("nvfp4 linear: unsupported policy");
    for (const auto* shape : kShapes)
        if (shape->n == n && shape->k == k) return *shape;
    throw std::invalid_argument("nvfp4 linear: unsupported shape");
}
} // namespace

bool nvfp4_registered(std::int32_t n, std::int32_t k) {
    for (const auto* shape : kShapes)
        if (shape->n == n && shape->k == k) return true;
    return false;
}

#ifdef NINFER_VOLTA_BUILD
// The quadpair-split-N A16 route (nvfp4_volta_qpn_gemm, the sm_70 A16 kernel family). Each gate
// answers only an admissible geometry: the batch route beyond the precast band (a prepacked
// weight), precast within its band, and QPN2 within its T band (T=1 only for a prepacked
// weight). Anything the family does not cover returns false, so the caller keeps its own A16
// kernel. It is an A16 route answering the BF16 result; a tensor-parallel rank's FP32 partial
// sum returns from its branch before any of these sites, so it never reaches here.
static bool dispatch_qpn_a16(const Tensor& x, const Weight& weight, Tensor& out,
                             WorkspaceArena* workspace, cudaStream_t stream) {
    // The QPN units carry sm_70 m8n8k4 PTX and are built for 70-real alone, so the route answers
    // only on a Volta card. Another tier of a multi-architecture build keeps its own A16 kernel.
    if (!current_device_volta()) { return false; }
    const std::int32_t t = x.ne[1];
    if (workspace != nullptr) {
        if (weight.layout == QuantLayout::VoltaQpnPrepacked &&
            nvfp4_volta_batch_supported(weight.n, weight.k, t)) {
            launch_nvfp4_volta_batch(x, weight, out, *workspace, stream);
            return true;
        }
        if (nvfp4_volta_qpn_precast_supported(weight.n, weight.k, t)) {
            launch_nvfp4_volta_qpn_precast(x, weight, out, *workspace, stream);
            return true;
        }
    }
    // QPN2 takes T=1 for prepacked runtime weights; checkpoint-native (portable) T=1 keeps the
    // caller's SIMT A16 route, mirroring the reference's semantic-op plan.
    if (nvfp4_volta_qpn_supported(weight.n, weight.k, t) &&
        (t != 1 || weight.layout == QuantLayout::VoltaQpnPrepacked)) {
        launch_nvfp4_volta_qpn(x, weight, out, stream);
        return true;
    }
    return false;
}

// The A16 route's scratch envelope. It is a capacity, so it is not tier-gated: the query can run
// on a host with no CUDA context, where a tier probe cannot be asked. A multi-architecture build
// running a non-Volta card therefore reserves this envelope without using it.
static std::size_t volta_qpn_a16_workspace_bytes(std::int32_t n, std::int32_t k,
                                                 std::int32_t max_tokens) {
    return std::max(nvfp4_volta_qpn_precast_workspace_bytes(n, k, max_tokens),
                    nvfp4_volta_batch_workspace_bytes(n, k, max_tokens));
}
#else
static std::size_t volta_qpn_a16_workspace_bytes(std::int32_t, std::int32_t, std::int32_t) {
    return 0;
}
#endif // NINFER_VOLTA_BUILD

static std::size_t nvfp4_linear_workspace_capacity_bytes_own(std::int32_t n, std::int32_t k,
                                                             LinearPolicy policy,
                                                             std::int32_t min_tokens,
                                                             std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("nvfp4 linear workspace: invalid token interval");
    const auto& shape = resolve_shape(n, k, policy);
    if (allows_a4(policy) && shape.uses_a4(min_tokens, max_tokens))
        return nvfp4_w4a4_workspace_capacity_bytes(max_tokens, k);
    // The A16 route answers with no scratch except the QPN precast/batch bands (sm_70); 0 elsewhere.
    return volta_qpn_a16_workspace_bytes(n, k, max_tokens);
}

std::size_t nvfp4_linear_workspace_capacity_bytes(std::int32_t n, std::int32_t k,
                                                  LinearPolicy policy, std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("nvfp4 linear workspace: invalid token interval");
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("nvfp4 linear workspace: unsupported policy");
    const bool registered = nvfp4_registered(n, k);
    // The int8 family's route is shape-generic -- its grid comes from N and its k-tiles from K at
    // launch time -- so plain Linear's envelope under this policy is the same on either table: the
    // unified one answers both the registered rows and the alignment admission for a geometry with
    // no row. The flag is authoritative: no own-table width falls back to A16.
    if (allows_nvfp4_int8(policy)) {
        return unified::nvfp4_linear_workspace_capacity_bytes(n, k, policy, min_tokens, max_tokens);
    }
    return capacity_by_table(
        min_tokens, max_tokens,
        [](std::int32_t width) { return linear_route_table(LinearRouteFamily::Nvfp4, width); },
        [&](LinearRouteTable table, std::int32_t first, std::int32_t last) -> std::size_t {
            // A geometry no table names runs the general runtime-shape route whenever the policy
            // allows one: A4 above its crossover (a tensor-parallel share's rows), A16 below it
            // and for every A16 request, which needs no scratch. This holds on either table --
            // the runtime shape is the route a geometry with no row answers on.
            if (!registered) {
                if (allows_a4(policy) && nvfp4_general_uses_a4(k, last))
                    return unified::nvfp4_a4_workspace_capacity_bytes(last, k);
                // The rowless A16 route answers with no scratch except the QPN precast/batch bands.
                return volta_qpn_a16_workspace_bytes(n, k, last);
            }
            return table == LinearRouteTable::Unified
                       ? unified::nvfp4_linear_workspace_capacity_bytes(n, k, policy, first, last)
                       : nvfp4_linear_workspace_capacity_bytes_own(n, k, policy, first, last);
        });
}

void nvfp4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream) {
    validate_nvfp4_weight(weight, "nvfp4 linear");
    if (x.ne[1] <= 0) throw std::invalid_argument("nvfp4 linear: T must be positive");
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("nvfp4 linear: unsupported policy");
    const bool registered = nvfp4_registered(weight.n, weight.k);
    const bool unified_table =
        linear_route_table(LinearRouteFamily::Nvfp4, x.ne[1]) == LinearRouteTable::Unified;
    // The int8 flag is authoritative for plain Linear on either table: the family's route is
    // shape-generic (its grid comes from N and its k-tiles from K at launch time), so an own-table
    // width takes it too instead of refusing or falling back to A16. A geometry its alignment
    // contract cannot tile is refused by the launcher, not answered by a slower composition. The
    // route also writes whichever dtype the result names -- BF16 on one device, FP32 for a
    // tensor-parallel rank's partial sum, which the ranks add before the one rounding
    // (core/tensor_parallel.h) -- so the flag answers an FP32 result with its own s8 mainloop
    // rather than losing it to the A16 composition.
    if (allows_nvfp4_int8(policy)) {
        unified::nvfp4_dispatch(x, weight, out, policy, workspace, stream);
        return;
    }
    // Under every other policy an FP32 result -- still a rank's partial sum -- takes the general
    // runtime-shape route: A4 for a share above its crossover, A16 otherwise and for a registered
    // row a table still covers.
    if (out.dtype == DType::FP32) {
        if (!registered && allows_a4(policy) && nvfp4_general_uses_a4(weight.k, x.ne[1])) {
            if (workspace == nullptr)
                throw std::invalid_argument("nvfp4 A4 linear requires caller workspace");
            return nvfp4_general_a4(x, weight, out, *workspace, stream);
        }
        return nvfp4_general_a16(x, weight, out, stream);
    }
    // A geometry no table names runs the general runtime-shape route whatever table its width
    // resolves to: a tensor-parallel share's rows, whole runtime-shape tiles, A4 above the
    // crossover and A16 below it. That route is the rowless geometry's composition, so it stands
    // ahead of either table's row lookup.
    if (!registered) {
        if (allows_a4(policy) && nvfp4_general_uses_a4(weight.k, x.ne[1])) {
            if (workspace == nullptr)
                throw std::invalid_argument("nvfp4 A4 linear requires caller workspace");
            return nvfp4_general_a4(x, weight, out, *workspace, stream);
        }
#ifdef NINFER_VOLTA_BUILD
        if (dispatch_qpn_a16(x, weight, out, workspace, stream))
            return;
#endif
        return nvfp4_general_a16(x, weight, out, stream);
    }
    // A registered row whose width resolves to the unified table is the unified dispatcher's.
    if (unified_table) {
        unified::nvfp4_dispatch(x, weight, out, policy, workspace, stream);
        return;
    }
    const auto& shape = resolve_shape(weight.n, weight.k, policy);
    if (!allows_a4(policy) || !shape.uses_a4(x.ne[1], x.ne[1])) {
#ifdef NINFER_VOLTA_BUILD
        if (dispatch_qpn_a16(x, weight, out, workspace, stream))
            return;
#endif
        return shape.a16(x, weight, out, stream);
    }
    if (workspace == nullptr)
        throw std::invalid_argument("nvfp4 A4 linear requires caller workspace");
    auto scope         = workspace->scope();
    const auto scratch = allocate_nvfp4_w4a4_workspace(*workspace, x.ne[1], weight.k);
    shape.a4(x, weight, out, scratch, stream);
}
} // namespace ninfer::ops::detail
