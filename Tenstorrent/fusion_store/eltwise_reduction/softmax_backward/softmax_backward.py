import struct
import ttnn

# Softmax backward kernel v18
# dx = y * (grad - sum(y * grad, dim=-1, keepdim=True))
# Optimizations applied:
# v7-v10: Initial working versions with fix iterations
# v11-v13: Single-pass reader with L1 caching (3.51x)
# v14-v17: Interleaved reads, hoisted inits, cb_reserve_back ordering (3.79x)
# v18: Merge template compute structure with single-pass L1 caching.
#      - Read y/grad ONCE per row into Wt-deep cache CBs (halves DRAM traffic)
#      - Use indexed CB access in compute for both phases
#      - Use noc_async_read_page for potentially faster reads
#      - Clean init choreography from template (reduce_uninit, sub_bcast re-arm)
#      - HiFi2 + fp32 reduce accumulation for precision
# v19: Batch NoC reads - reserve Wt tiles at once, issue all reads, single barrier.
#      Maximizes NoC utilization by having Wt outstanding reads in flight.
# v20: Enable math_approx_mode for faster FPU ops.
# v21: Increase output CB depth for better writer overlap, reduce init overhead.
# v22: Interleave y/grad reads with single barrier, writer uses flushed for most tiles.
# v23: Write barrier coalescing - single barrier at end of writer, larger output CB.
# v24: Reorder init calls before cb_reserve/wait for better pipelining.
# v25: Batch 2 tiles per tile_regs cycle in Phase 1a to reduce acquire/release overhead.
# v26: Batch 2 tiles per tile_regs cycle in Phase 2 (sub_bcast pairs + mul pairs).
# v27: Batch 4 tiles per tile_regs cycle (max dst budget with fp32_dest_acc_en).

reader_kernel_src = r"""
// Reader: reads y and grad tiles ONCE per row into Wt-deep cache CBs.
// Generates persistent scaler tile (1.0) for reduce.
// Single-pass design halves DRAM bandwidth vs two-pass approach.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/deprecated/tt_dnn/kernels/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t y_addr             = get_common_arg_val<uint32_t>(0);
    const uint32_t grad_addr          = get_common_arg_val<uint32_t>(1);
    const uint32_t base_rows_per_core = get_common_arg_val<uint32_t>(2);
    const uint32_t extra_row_range    = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_x        = get_common_arg_val<uint32_t>(4);
    const uint32_t grid_size_y        = get_common_arg_val<uint32_t>(5);
    const uint32_t Wt                 = get_common_arg_val<uint32_t>(6);

    constexpr uint32_t packed_scaler  = get_compile_time_arg_val(0);
    constexpr auto y_ta_args          = TensorAccessorArgs<1>();
    constexpr auto grad_ta_args       = TensorAccessorArgs<y_ta_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_y_cache     = 0;   // Wt-deep cache for y tiles
    constexpr uint32_t cb_grad_cache  = 1;   // Wt-deep cache for grad tiles
    constexpr uint32_t cb_scaler      = 2;   // persistent 1.0 scaler

    // Work distribution
    const uint32_t core_x = get_absolute_logical_x();
    const uint32_t core_y = get_absolute_logical_y();
    const uint32_t core_id = core_x + core_y * grid_size_x;
    const uint32_t row_start =
        core_id * base_rows_per_core +
        ((core_id < extra_row_range) ? core_id : extra_row_range);
    const uint32_t rows_this_core =
        base_rows_per_core + ((core_id < extra_row_range) ? 1u : 0u);

    if (rows_this_core == 0) return;

    // Generate scaler tile once - persistent, never popped by compute
    generate_reduce_scaler(cb_scaler, packed_scaler);

    const uint32_t tile_bytes = get_tile_size(cb_y_cache);
    auto y_acc    = TensorAccessor(y_ta_args, y_addr, tile_bytes);
    auto grad_acc = TensorAccessor(grad_ta_args, grad_addr, tile_bytes);

    // For each row, read all Wt y tiles and Wt grad tiles into cache CBs.
    // Batch all y reads then barrier, then batch all grad reads then barrier.
    // cb_reserve_back(cb, Wt) reserves Wt contiguous slots; get_write_ptr gives
    // the start address. We manually compute per-tile addresses.
    const uint32_t y_tile_bytes = get_tile_size(cb_y_cache);
    const uint32_t grad_tile_bytes = get_tile_size(cb_grad_cache);

    for (uint32_t r = 0; r < rows_this_core; ++r) {
        const uint32_t base_tile = (row_start + r) * Wt;

        // Issue ALL 2*Wt reads (y and grad interleaved) with a single barrier.
        // This maximizes outstanding NoC requests for better bandwidth utilization.
        cb_reserve_back(cb_y_cache, Wt);
        cb_reserve_back(cb_grad_cache, Wt);
        uint32_t y_base_addr = get_write_ptr(cb_y_cache);
        uint32_t grad_base_addr = get_write_ptr(cb_grad_cache);
        for (uint32_t w = 0; w < Wt; ++w) {
            noc_async_read_page(base_tile + w, y_acc, y_base_addr + w * y_tile_bytes);
            noc_async_read_page(base_tile + w, grad_acc, grad_base_addr + w * grad_tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_y_cache, Wt);
        cb_push_back(cb_grad_cache, Wt);
    }
}
"""

compute_kernel_src = r"""
// Compute kernel for softmax backward v18
// Uses indexed CB access on Wt-deep y_cache and grad_cache.
// Phase 1a: mul y[w]*grad[w] -> cb_ygrad for all w (indexed access)
// Phase 1b: reduce all cb_ygrad tiles -> cb_sum (fp32 accumulation)
// Phase 2:  for each w: y[w] * (grad[w] - bcast_col(sum)) -> output (indexed access)
// Single-pass: y and grad cached in L1, no second DRAM read needed.

#include <cstdint>

#define REDUCE_OP  PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW

#include "compute_kernel_api/common.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t base_rows_per_core = get_common_arg_val<uint32_t>(0);
    const uint32_t extra_row_range    = get_common_arg_val<uint32_t>(1);
    const uint32_t grid_size_x        = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_y        = get_common_arg_val<uint32_t>(3);
    const uint32_t Wt                 = get_common_arg_val<uint32_t>(4);

    const uint32_t core_x = get_absolute_logical_x();
    const uint32_t core_y = get_absolute_logical_y();
    const uint32_t core_id = core_x + core_y * grid_size_x;
    const uint32_t rows_this_core =
        base_rows_per_core + ((core_id < extra_row_range) ? 1u : 0u);

    if (rows_this_core == 0) return;

    constexpr uint32_t cb_y_cache    = tt::CBIndex::c_0;   // Wt-deep y cache
    constexpr uint32_t cb_grad_cache = tt::CBIndex::c_1;   // Wt-deep grad cache
    constexpr uint32_t cb_scaler     = tt::CBIndex::c_2;   // persistent 1.0 scaler
    constexpr uint32_t cb_ygrad      = tt::CBIndex::c_24;  // Wt-deep y*grad intermediate
    constexpr uint32_t cb_sum        = tt::CBIndex::c_25;  // 1 tile, row-sum result
    constexpr uint32_t cb_diff       = tt::CBIndex::c_26;  // 1 tile, grad - bcast(sum)
    constexpr uint32_t cb_out        = tt::CBIndex::c_16;  // output

    // One-time init
    binary_op_init_common(cb_y_cache, cb_grad_cache, cb_ygrad);

    // Wait for persistent scaler tile (generated once by reader, never popped)
    cb_wait_front(cb_scaler, 1);

    for (uint32_t row = 0; row < rows_this_core; ++row) {

        // Wait for all Wt y and grad tiles cached by reader
        cb_wait_front(cb_y_cache, Wt);
        cb_wait_front(cb_grad_cache, Wt);

        // === Phase 1a: y[w] * grad[w] -> cb_ygrad, using indexed CB access ===
        // Batch up to 4 tiles per tile_regs cycle (max dst regs with fp32_dest_acc_en=True).
        // This reduces acquire/release overhead by up to 4x vs single-tile processing.
        mul_tiles_init(cb_y_cache, cb_grad_cache);
        {
            uint32_t w = 0;
            // Process quads of tiles
            for (; w + 3 < Wt; w += 4) {
                cb_reserve_back(cb_ygrad, 4);
                tile_regs_acquire();
                mul_tiles(cb_y_cache, cb_grad_cache, w, w, 0);
                mul_tiles(cb_y_cache, cb_grad_cache, w + 1, w + 1, 1);
                mul_tiles(cb_y_cache, cb_grad_cache, w + 2, w + 2, 2);
                mul_tiles(cb_y_cache, cb_grad_cache, w + 3, w + 3, 3);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_ygrad);
                pack_tile(1, cb_ygrad);
                pack_tile(2, cb_ygrad);
                pack_tile(3, cb_ygrad);
                tile_regs_release();
                cb_push_back(cb_ygrad, 4);
            }
            // Handle remainder (1-3 tiles)
            uint32_t rem = Wt - w;
            if (rem > 0) {
                cb_reserve_back(cb_ygrad, rem);
                tile_regs_acquire();
                for (uint32_t i = 0; i < rem; ++i) {
                    mul_tiles(cb_y_cache, cb_grad_cache, w + i, w + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < rem; ++i) {
                    pack_tile(i, cb_ygrad);
                }
                tile_regs_release();
                cb_push_back(cb_ygrad, rem);
            }
        }

        // === Phase 1b: reduce all Wt y*grad tiles -> single column vector ===
        // All reduce_tile calls in one tile_regs block for proper accumulation.
        // Third template arg (true) required when fp32_dest_acc_en=True.
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ygrad, cb_scaler, cb_sum);
        cb_reserve_back(cb_sum, 1);
        tile_regs_acquire();
        for (uint32_t w = 0; w < Wt; ++w) {
            cb_wait_front(cb_ygrad, 1);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ygrad, cb_scaler, 0, 0, 0);
            cb_pop_front(cb_ygrad, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sum);
        tile_regs_release();
        cb_push_back(cb_sum, 1);
        reduce_uninit<true>();  // restores packer masks for non-reduce ops

        // === Phase 2: y[w] * (grad[w] - bcast_col(sum)) -> output ===
        // Uses indexed CB access on y_cache and grad_cache (still in L1).
        // Process 2 sub_bcasts at a time, pack both, then 2 muls at a time.
        // This reduces tile_regs acquire/release overhead by 2x.
        cb_wait_front(cb_sum, 1);

        {
            uint32_t w = 0;
            // Process quads for Phase 2 (4 dst regs available)
            for (; w + 3 < Wt; w += 4) {
                // Sub-bcast quad: grad[w..w+3] - bcast(sum)
                cb_reserve_back(cb_diff, 4);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; ++i) {
                    sub_bcast_cols_init_short(cb_grad_cache, cb_sum);
                    sub_tiles_bcast<BroadcastType::COL>(cb_grad_cache, cb_sum, w + i, 0, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_diff);
                tile_regs_release();
                cb_push_back(cb_diff, 4);

                // Mul quad: y[w..w+3] * diff[0..3]
                mul_tiles_init(cb_y_cache, cb_diff);
                cb_wait_front(cb_diff, 4);
                cb_reserve_back(cb_out, 4);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; ++i) {
                    mul_tiles(cb_y_cache, cb_diff, w + i, i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 4);
                cb_pop_front(cb_diff, 4);
            }
            // Handle remainder (1-3 tiles)
            uint32_t rem = Wt - w;
            if (rem > 0) {
                cb_reserve_back(cb_diff, rem);
                tile_regs_acquire();
                for (uint32_t i = 0; i < rem; ++i) {
                    sub_bcast_cols_init_short(cb_grad_cache, cb_sum);
                    sub_tiles_bcast<BroadcastType::COL>(cb_grad_cache, cb_sum, w + i, 0, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < rem; ++i) pack_tile(i, cb_diff);
                tile_regs_release();
                cb_push_back(cb_diff, rem);

                mul_tiles_init(cb_y_cache, cb_diff);
                cb_wait_front(cb_diff, rem);
                cb_reserve_back(cb_out, rem);
                tile_regs_acquire();
                for (uint32_t i = 0; i < rem; ++i) {
                    mul_tiles(cb_y_cache, cb_diff, w + i, i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < rem; ++i) pack_tile(i, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, rem);
                cb_pop_front(cb_diff, rem);
            }
        }

        // Release cached tiles and row sum for this row
        cb_pop_front(cb_sum, 1);
        cb_pop_front(cb_y_cache, Wt);
        cb_pop_front(cb_grad_cache, Wt);
    }
}
} // namespace NAMESPACE
"""

writer_kernel_src = r"""
// Writer kernel for softmax backward v18
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr           = get_common_arg_val<uint32_t>(0);
    const uint32_t base_rows_per_core = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_row_range    = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x        = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y        = get_common_arg_val<uint32_t>(4);
    const uint32_t Wt                 = get_common_arg_val<uint32_t>(5);

    constexpr auto out_ta_args = TensorAccessorArgs<0>();

    const uint32_t core_x = get_absolute_logical_x();
    const uint32_t core_y = get_absolute_logical_y();
    const uint32_t core_id = core_x + core_y * grid_size_x;
    const uint32_t row_start =
        core_id * base_rows_per_core +
        ((core_id < extra_row_range) ? core_id : extra_row_range);
    const uint32_t rows_this_core =
        base_rows_per_core + ((core_id < extra_row_range) ? 1u : 0u);

    if (rows_this_core == 0) return;

    constexpr uint32_t cb_out = 16;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    auto out_acc = TensorAccessor(out_ta_args, out_addr, tile_bytes);

    // Write output tiles with barrier coalescing: use noc_async_writes_flushed()
    // for all tiles (just ensures request is dispatched), single barrier at end.
    // Safe because cb_out depth is large enough that by the time the CB wraps,
    // earlier writes have completed (NoC write latency << full row compute time).
    for (uint32_t r = 0; r < rows_this_core; ++r) {
        const uint32_t base_tile = (row_start + r) * Wt;
        for (uint32_t w = 0; w < Wt; ++w) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(base_tile + w, out_acc, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    // Single barrier after all writes to ensure completion before kernel exits
    noc_async_write_barrier();
}
"""


def _pack_two_bf16_in_u32(x: float) -> int:
    """Pack a float as two bf16 values in a uint32."""
    f32 = struct.pack(">f", float(x))
    bf16 = struct.unpack(">H", f32[:2])[0]
    return (bf16 << 16) | bf16


def host(y: ttnn.Tensor, grad: ttnn.Tensor, dim: int = -1) -> ttnn.Tensor:
    shape = list(y.shape)
    H = int(shape[-2])
    W = int(shape[-1])
    Ht = (H + 31) // 32
    Wt = (W + 31) // 32
    NC = 1
    for d in shape[:-2]:
        NC *= int(d)
    num_rows = NC * Ht

    device = y.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device=device,
    )

    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
    )
    total_cores = grid.x * grid.y
    base_rows_per_core = num_rows // total_cores
    extra_row_range = num_rows % total_cores

    tile_bytes = 2048  # bf16 tile = 32*32*2
    scaler_tile_bytes = 2048

    # CB indices matching kernel constants
    cb_y_cache, cb_grad_cache, cb_scaler = 0, 1, 2
    cb_ygrad, cb_sum, cb_diff, cb_out = 24, 25, 26, 16
    # Larger output CB for writer barrier coalescing - holds more tiles in flight
    out_depth = min(Wt, 8)

    def _cb(idx, n, page):
        return ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(
                buffer_index=idx, data_format=ttnn.bfloat16, page_size=page)],
        )

    # CB depths:
    # - y_cache/grad_cache: Wt tiles (one full row cached in L1)
    # - ygrad: Wt tiles (produced by Phase 1a, consumed by Phase 1b)
    # - sum: 1 tile (column vector from reduce)
    # - diff: 1 tile (intermediate grad - bcast(sum))
    # - scaler: 1 tile (persistent 1.0)
    # - output: 2 tiles (double buffer for writer overlap)
    cbs = [
        _cb(cb_y_cache,    Wt, tile_bytes),
        _cb(cb_grad_cache, Wt, tile_bytes),
        _cb(cb_scaler,     1,  scaler_tile_bytes),
        _cb(cb_ygrad,      Wt, tile_bytes),
        _cb(cb_sum,        1,  tile_bytes),
        _cb(cb_diff,       4,  tile_bytes),
        _cb(cb_out,        out_depth, tile_bytes),
    ]

    packed_scaler = _pack_two_bf16_in_u32(1.0)

    y_acc = ttnn.TensorAccessorArgs(y)
    grad_acc = ttnn.TensorAccessorArgs(grad)
    out_acc = ttnn.TensorAccessorArgs(out)

    reader_ct = (
        [packed_scaler]
        + y_acc.get_compile_time_args()
        + grad_acc.get_compile_time_args()
    )
    writer_ct = out_acc.get_compile_time_args()

    reader_rt = [
        y.buffer_address(), grad.buffer_address(),
        base_rows_per_core, extra_row_range, grid.x, grid.y, Wt,
    ] + y_acc.get_common_runtime_args() + grad_acc.get_common_runtime_args()

    compute_rt = [base_rows_per_core, extra_row_range, grid.x, grid.y, Wt]

    writer_rt = [
        out.buffer_address(),
        base_rows_per_core, extra_row_range, grid.x, grid.y, Wt,
    ] + out_acc.get_common_runtime_args()

    reader_k = ttnn.KernelDescriptor(
        kernel_source=reader_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=[],
        common_runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute_k = ttnn.KernelDescriptor(
        kernel_source=compute_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=[],
        runtime_args=[],
        common_runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            fp32_dest_acc_en=True,
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
        ),
    )
    writer_k = ttnn.KernelDescriptor(
        kernel_source=writer_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=[],
        common_runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )

    program = ttnn.ProgramDescriptor(
        kernels=[reader_k, compute_k, writer_k],
        cbs=cbs,
        semaphores=[],
    )
    return ttnn.generic_op([y, grad, out], program)
