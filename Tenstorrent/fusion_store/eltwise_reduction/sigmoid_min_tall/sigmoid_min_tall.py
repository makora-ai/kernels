# SPDX-License-Identifier: Apache-2.0
import struct
import ttnn

# -----------------------------------------------------------------------------
# Reader: streams tiles for either:
#   - mode 0 (tilewise): Wt=1 so "out tiles" == "in tiles"
#   - mode 1 (reduce W): reads Wt input tiles per output tile-row
# Also optionally generates a reduce scaler tile in CB2 (for mode 1).
# -----------------------------------------------------------------------------
reader_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "dataflow_api.h"
#include "ttnn/cpp/ttnn/deprecated/tt_dnn/kernels/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    // Common RT args
    const uint32_t src_addr                = get_common_arg_val<uint32_t>(0);
    const uint32_t base_out_tiles_per_core = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_out_tile_range    = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x             = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y             = get_common_arg_val<uint32_t>(4);
    const uint32_t Wt                      = get_common_arg_val<uint32_t>(5);  // input tiles per output tile

    // CT args
    constexpr uint32_t do_scaler          = get_compile_time_arg_val(0); // 0/1
    constexpr uint32_t packed_bf16_scaler = get_compile_time_arg_val(1);
    constexpr auto src_ta_args            = TensorAccessorArgs<2>();

    // Work split in units of OUTPUT tiles
    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t start_out_tile =
        core_idx * base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? core_idx : extra_out_tile_range);
    const uint32_t n_out_tiles =
        base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? 1u : 0u);

    // Each output tile consumes Wt input tiles (contiguous in tile-id order)
    const uint32_t start_in_tile = start_out_tile * Wt;
    const uint32_t n_in_tiles = n_out_tiles * Wt;

    constexpr uint32_t cb_in0    = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;

    if constexpr (do_scaler == 1) {
        // Generate scaler tile once per core (compute will wait on it and never pop)
        generate_reduce_scaler(cb_scaler, packed_bf16_scaler);
    }

    const uint32_t tile_bytes = get_tile_size(cb_in0);
    auto src = TensorAccessor(src_ta_args, src_addr, tile_bytes);

    constexpr uint32_t onetile = 1;
    for (uint32_t t = 0; t < n_in_tiles; ++t) {
        cb_reserve_back(cb_in0, onetile);
        const uint32_t l1_write_addr = get_write_ptr(cb_in0);
        noc_async_read_page(start_in_tile + t, src, l1_write_addr);
        noc_async_read_barrier();
        cb_push_back(cb_in0, onetile);
    }
}
"""

# -----------------------------------------------------------------------------
# Compute:
#   mode 0: neg_sigmoid = -sigmoid(a)      (tilewise)
#   mode 1: out = -max(neg_sigmoid, W)     (reduce MAX then negate => MIN of sigmoid)
#
# Note: MIN isn't HW-supported in reduce, so we use:
#   min(sigmoid(a)) = -max(-sigmoid(a))
# -----------------------------------------------------------------------------
compute_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#define REDUCE_OP  PoolType::MAX
#define REDUCE_DIM REDUCE_ROW

#include "compute_kernel_api/common.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/pack.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/compute_kernel_hw_startup.h"

// SFPU (sigmoid) + (negative)
#define SFPU_OP_COMPUTE_KERNEL_API_INCLUDE 1
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/eltwise_unary/negative.h"

namespace NAMESPACE {
void MAIN {
    // CT args
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    // mode == 0: neg_sigmoid = -sigmoid(a), expects runtime Wt == 1 mapping (1 input tile -> 1 output tile)
    // mode == 1: reduce MAX along W on input (neg_sigmoid) and then negate output: out = -MAX(neg_sigmoid)

    // Common RT args
    const uint32_t base_out_tiles_per_core = get_common_arg_val<uint32_t>(0);
    const uint32_t extra_out_tile_range    = get_common_arg_val<uint32_t>(1);
    const uint32_t grid_size_x             = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_y             = get_common_arg_val<uint32_t>(3);
    const uint32_t Wt                      = get_common_arg_val<uint32_t>(4);

    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t n_out_tiles =
        base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? 1u : 0u);

    constexpr uint32_t cb_in0    = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_out    = tt::CBIndex::c_16;

    constexpr uint32_t onetile = 1;

    if constexpr (mode == 0) {
        // Tilewise SFPU pipeline
        init_sfpu(cb_in0, cb_out);

        // Configure unpacker for CB->DST copies
        copy_tile_init(cb_in0);

        #ifdef TRISC_MATH
        sigmoid_tile_init();
        negative_tile_init();
        #endif

        for (uint32_t t = 0; t < n_out_tiles; ++t) {
            cb_reserve_back(cb_out, onetile);

            cb_wait_front(cb_in0, onetile);

            tile_regs_acquire();

            // DST[0] = a
            copy_tile(cb_in0, 0, 0);

            // DST[0] = -sigmoid(a)
            #ifdef TRISC_MATH
            sigmoid_tile(0);
            negative_tile(0);
            #endif

            tile_regs_commit();

            // free input early
            cb_pop_front(cb_in0, onetile);

            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();

            cb_push_back(cb_out, onetile);
        }

    } else {
        // Reduce MAX across W tiles, then negate => -max(-sigmoid(a)) == min(sigmoid(a))
        compute_kernel_hw_startup(cb_in0, cb_scaler, cb_out);
        reduce_init(cb_in0, cb_scaler, cb_out);

        // scaler tile from reader; never pop
        cb_wait_front(cb_scaler, 1);

        #ifdef TRISC_MATH
        negative_tile_init();
        #endif

        for (uint32_t out_t = 0; out_t < n_out_tiles; ++out_t) {
            tile_regs_acquire();

            // Accumulate MAX over width-tiles for this output row-tile
            for (uint32_t wt = 0; wt < Wt; ++wt) {
                cb_wait_front(cb_in0, onetile);
                reduce_tile(cb_in0, cb_scaler, /*itile=*/0, /*itile_scaler=*/0, /*idst=*/0);
                cb_pop_front(cb_in0, onetile);
            }

            // out = -MAX(neg_sigmoid) = MIN(sigmoid)
            #ifdef TRISC_MATH
            negative_tile(0);
            #endif

            tile_regs_commit();

            cb_reserve_back(cb_out, onetile);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, onetile);
        }

        reduce_uninit();
    }
}
}  // namespace NAMESPACE
"""

# -----------------------------------------------------------------------------
# Writer: writes OUTPUT tiles (tilewise for mode0, reduced tiles for mode1)
# -----------------------------------------------------------------------------
writer_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    // Common RT args
    const uint32_t dst_addr                = get_common_arg_val<uint32_t>(0);
    const uint32_t base_out_tiles_per_core = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_out_tile_range    = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x             = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y             = get_common_arg_val<uint32_t>(4);

    // Work split in units of OUTPUT tiles
    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t start_out_tile =
        core_idx * base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? core_idx : extra_out_tile_range);
    const uint32_t n_out_tiles =
        base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? 1u : 0u);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr auto dst_ta_args = TensorAccessorArgs<0>();

    const uint32_t tile_bytes = get_tile_size(cb_out);
    auto dst = TensorAccessor(dst_ta_args, dst_addr, tile_bytes);

    constexpr uint32_t onetile = 1;
    for (uint32_t t = 0; t < n_out_tiles; ++t) {
        cb_wait_front(cb_out, onetile);
        const uint32_t l1_read_addr = get_read_ptr(cb_out);
        noc_async_write_page(start_out_tile + t, dst, l1_read_addr);
        noc_async_write_barrier();
        cb_pop_front(cb_out, onetile);
    }
}
"""

# -----------------------------------------------------------------------------
# Host
# -----------------------------------------------------------------------------
def _pack_two_bf16_in_u32(x: float) -> int:
    """Pack float -> bf16 (trunc), duplicated into both halves of uint32."""
    bf16 = struct.unpack(">H", struct.pack(">f", float(x))[:2])[0]
    return (bf16 << 16) | bf16


def _tile_size_bytes(dtype: ttnn.DataType) -> int:
    if dtype == ttnn.float32:
        return 32 * 32 * 4
    if dtype == ttnn.bfloat16:
        return 32 * 32 * 2
    raise RuntimeError(f"Unsupported dtype for this custom kernel: {dtype}")


def host(a: ttnn.Tensor) -> ttnn.Tensor:
    """
    Manual implementation of:
        x = sigmoid(a)
        y = min(x, dim=-1)    # keepdim=False

    Implemented as 2 custom programs (each is Reader-Compute-Writer):
      (1) neg_sigmoid = -sigmoid(a)
      (2) out_keepdim = -max(neg_sigmoid, dim=-1)  == min(sigmoid(a))
          then squeeze dim=-1 to match keepdim=False
    """
    if a.layout != ttnn.TILE_LAYOUT:
        raise RuntimeError("This custom kernel only supports TILE_LAYOUT input")
    if a.dtype not in (ttnn.bfloat16, ttnn.float32):
        raise RuntimeError("This custom kernel supports only BF16 and FP32")
    shape = list(a.shape)
    if len(shape) < 2:
        raise RuntimeError("min(dim=-1) requires rank >= 2 for this custom kernel")

    H = int(shape[-2])
    W = int(shape[-1])

    device = a.device()
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
    )
    total_cores = grid.x * grid.y

    Ht = (H + 31) // 32
    Wt = (W + 31) // 32
    NC = 1
    for d in shape[:-2]:
        NC *= int(d)

    # CBs (must match kernels)
    cb_in0 = 0
    cb_scaler = 2
    cb_out = 16

    in_tile_bytes = _tile_size_bytes(a.dtype)
    out_tile_bytes = _tile_size_bytes(a.dtype)
    scaler_tile_bytes = 32 * 32 * 2  # generate_reduce_scaler produces BF16 tile

    cb_in0_desc = ttnn.CBDescriptor(
        total_size=4 * in_tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_in0, data_format=a.dtype, page_size=in_tile_bytes)],
    )
    cb_scaler_desc = ttnn.CBDescriptor(
        total_size=1 * scaler_tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cb_scaler, data_format=ttnn.bfloat16, page_size=scaler_tile_bytes)
        ],
    )
    cb_out_desc = ttnn.CBDescriptor(
        total_size=2 * out_tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=a.dtype, page_size=out_tile_bytes)],
    )

    compute_cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=(a.dtype == ttnn.float32))

    # -------------------------------------------------------------------------
    # Program 1: neg_sigmoid = -sigmoid(a)  (tilewise, Wt_for_reader = 1)
    # -------------------------------------------------------------------------
    neg_sigmoid = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), a.dtype, ttnn.TILE_LAYOUT, device)

    num_tiles_stage1 = NC * Ht * Wt
    base1 = num_tiles_stage1 // total_cores
    extra1 = num_tiles_stage1 % total_cores

    reader1_ct = [0, 0]  # do_scaler=0, packed_scaler unused
    reader1_ct.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    writer1_ct = []
    writer1_ct.extend(ttnn.TensorAccessorArgs(neg_sigmoid).get_compile_time_args())

    reader1_common = [a.buffer_address(), base1, extra1, grid.x, grid.y, 1]  # Wt=1 -> tilewise
    compute1_common = [base1, extra1, grid.x, grid.y, 1]
    writer1_common = [neg_sigmoid.buffer_address(), base1, extra1, grid.x, grid.y]

    prog1 = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=reader_kernel_src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=all_cores,
                compile_time_args=reader1_ct,
                runtime_args=[],
                common_runtime_args=reader1_common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=compute_kernel_src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=all_cores,
                compile_time_args=[0],  # mode 0
                runtime_args=[],
                common_runtime_args=compute1_common,
                config=compute_cfg,
            ),
            ttnn.KernelDescriptor(
                kernel_source=writer_kernel_src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=all_cores,
                compile_time_args=writer1_ct,
                runtime_args=[],
                common_runtime_args=writer1_common,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=[cb_in0_desc, cb_scaler_desc, cb_out_desc],
    )

    neg_sigmoid = ttnn.generic_op([a, neg_sigmoid], prog1)

    # -------------------------------------------------------------------------
    # Program 2: out_keepdim = -max(neg_sigmoid, dim=-1) == min(sigmoid(a))
    # -------------------------------------------------------------------------
    out_keepdim_shape = shape[:-1] + [1]
    out_keepdim = ttnn.allocate_tensor_on_device(ttnn.Shape(out_keepdim_shape), a.dtype, ttnn.TILE_LAYOUT, device)

    num_out_tiles_stage2 = NC * Ht  # output Wt_out = 1
    base2 = num_out_tiles_stage2 // total_cores
    extra2 = num_out_tiles_stage2 % total_cores

    packed_scaler_1 = _pack_two_bf16_in_u32(1.0)  # MAX scaling factor

    reader2_ct = [1, packed_scaler_1]  # do_scaler=1
    reader2_ct.extend(ttnn.TensorAccessorArgs(neg_sigmoid).get_compile_time_args())
    writer2_ct = []
    writer2_ct.extend(ttnn.TensorAccessorArgs(out_keepdim).get_compile_time_args())

    reader2_common = [neg_sigmoid.buffer_address(), base2, extra2, grid.x, grid.y, Wt]
    compute2_common = [base2, extra2, grid.x, grid.y, Wt]
    writer2_common = [out_keepdim.buffer_address(), base2, extra2, grid.x, grid.y]

    prog2 = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=reader_kernel_src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=all_cores,
                compile_time_args=reader2_ct,
                runtime_args=[],
                common_runtime_args=reader2_common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=compute_kernel_src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=all_cores,
                compile_time_args=[1],  # mode 1
                runtime_args=[],
                common_runtime_args=compute2_common,
                config=compute_cfg,
            ),
            ttnn.KernelDescriptor(
                kernel_source=writer_kernel_src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=all_cores,
                compile_time_args=writer2_ct,
                runtime_args=[],
                common_runtime_args=writer2_common,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=[cb_in0_desc, cb_scaler_desc, cb_out_desc],
    )

    out_keepdim = ttnn.generic_op([neg_sigmoid, out_keepdim], prog2)

    # Match keepdim=False semantics
    return ttnn.squeeze(out_keepdim, dim=-1)