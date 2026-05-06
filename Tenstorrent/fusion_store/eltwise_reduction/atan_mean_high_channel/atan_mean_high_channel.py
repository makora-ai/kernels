# SPDX-License-Identifier: Apache-2.0
import struct
import ttnn

# --------------------------------------------------------------------------------------------------
# Fused op:
#   x = atan(a)
#   y = mean(x, dim=-1)   (keepdim=False)
#
# Implementation strategy (tile layout):
# - Compute is done in keepdim form: output shape [..., H, 1] (Wt_out = 1)
# - Then we apply a final ttnn.squeeze(dim=-1) view to match keepdim=False shape [..., H]
#
# This avoids a tile-addressing mismatch that happens if we directly allocate the output as [..., H]
# (because tiled TensorAccessor linearization depends on shape).
# --------------------------------------------------------------------------------------------------

reader_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "dataflow_api.h"
#include "ttnn/cpp/ttnn/deprecated/tt_dnn/kernels/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    // Common RT args
    const uint32_t src_addr            = get_common_arg_val<uint32_t>(0);
    const uint32_t base_rows_per_core  = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_rows          = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x         = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y         = get_common_arg_val<uint32_t>(4);
    const uint32_t Wt                  = get_common_arg_val<uint32_t>(5);

    // Work split over "row tiles":
    // total_rows = outer * Ht
    // Each row consumes Wt input tiles (W-contiguous).
    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t start_row = core_idx * base_rows_per_core + ((core_idx < extra_rows) ? core_idx : extra_rows);
    const uint32_t n_rows    = base_rows_per_core + ((core_idx < extra_rows) ? 1u : 0u);

    const uint32_t start_tile_id = start_row * Wt;
    const uint32_t n_tiles       = n_rows * Wt;

    constexpr uint32_t cb_in0    = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;

    // CT args:
    //   0: packed bf16 scaler duplicated in u32
    constexpr uint32_t scaler_packed = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();

    // Generate scaler tile once per core into CB2 (compute will cb_wait_front on it and keep it resident)
    generate_reduce_scaler(cb_scaler, scaler_packed);

    const uint32_t tile_bytes = get_tile_size(cb_in0);
    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);

    constexpr uint32_t onetile = 1;
    for (uint32_t i = 0; i < n_tiles; ++i) {
        cb_reserve_back(cb_in0, onetile);
        const uint32_t l1_write_addr = get_write_ptr(cb_in0);

        noc_async_read_page(start_tile_id + i, src, l1_write_addr);
        noc_async_read_barrier();

        cb_push_back(cb_in0, onetile);
    }
}
"""

compute_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

// SFPU atan + fill (for zeroing accumulator)
#define SFPU_OP_TRIG_FAMILY_INCLUDE 1
#define SFPU_OP_FILL_INCLUDE 1
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"

// Reduction: mean over last dim (W) implemented as SUM with scaler = 1/W (logical W elements)
#define REDUCE_OP  PoolType::SUM
#define REDUCE_DIM REDUCE_ROW

#include "compute_kernel_api/common.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/compute_kernel_hw_startup.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/pack.h"
#include "compute_kernel_api/reg_api.h"
#include "compute_kernel_api/cb_api.h"

namespace NAMESPACE {
void MAIN {
    // Common RT args
    const uint32_t base_rows_per_core = get_common_arg_val<uint32_t>(0);
    const uint32_t extra_rows         = get_common_arg_val<uint32_t>(1);
    const uint32_t grid_size_x        = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_y        = get_common_arg_val<uint32_t>(3);
    const uint32_t Wt                 = get_common_arg_val<uint32_t>(4);

    // CT args
    const uint32_t chunk_tiles = get_compile_time_arg_val(0);

    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t n_rows = base_rows_per_core + ((core_idx < extra_rows) ? 1u : 0u);

    constexpr uint32_t cb_in0    = tt::CBIndex::c_0;   // input tiles
    constexpr uint32_t cb_tmp    = tt::CBIndex::c_1;   // atan tiles (chunk buffer)
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;   // scaler tile (bf16)
    constexpr uint32_t cb_acc    = tt::CBIndex::c_3;   // accumulator between chunks
    constexpr uint32_t cb_out    = tt::CBIndex::c_16;  // output tiles (keepdim: Wt_out=1)

    compute_kernel_hw_startup(cb_tmp, cb_scaler, cb_out);

    // Wait for scaler tile from reader; keep it resident (do not pop)
    cb_wait_front(cb_scaler, 1);

#ifdef TRISC_MATH
    atan_tile_init();
    fill_tile_init();
#endif

    constexpr uint32_t onetile = 1;

    for (uint32_t row = 0; row < n_rows; ++row) {
        for (uint32_t wt0 = 0; wt0 < Wt; wt0 += chunk_tiles) {
            const uint32_t remaining = Wt - wt0;
            const uint32_t clen = (remaining < chunk_tiles) ? remaining : chunk_tiles;
            const bool last_chunk = (wt0 + clen) == Wt;

            // -------------------------
            // Stage A: atan -> cb_tmp (clen tiles)
            //   Re-init SFPU plumbing each chunk because reduce_init configures pack/unpack for a different ocb.
            // -------------------------
            init_sfpu(cb_in0, cb_tmp);
            copy_tile_init(cb_in0);

            for (uint32_t j = 0; j < clen; ++j) {
                cb_wait_front(cb_in0, onetile);
                cb_reserve_back(cb_tmp, onetile);

                tile_regs_acquire();

                copy_tile(cb_in0, 0, 0);
#ifdef TRISC_MATH
                atan_tile(0);
#endif

                tile_regs_commit();

                cb_pop_front(cb_in0, onetile);

                tile_regs_wait();
                pack_tile(0, cb_tmp);
                tile_regs_release();

                cb_push_back(cb_tmp, onetile);
            }

            // -------------------------
            // Stage B: reduce cb_tmp -> dst0, spill to cb_acc or write to cb_out
            // -------------------------
            tile_regs_acquire();

            if (wt0 == 0) {
#ifdef TRISC_MATH
                fill_tile(0, 0.0f);
#endif
            } else {
                cb_wait_front(cb_acc, onetile);
                copy_tile_init(cb_acc);
                copy_tile(cb_acc, 0, 0);
                cb_pop_front(cb_acc, onetile);
            }

            const uint32_t ocb = last_chunk ? cb_out : cb_acc;

            // Restore reduction configuration after copy_tile_init / SFPU plumbing
            reduce_init(cb_tmp, cb_scaler, ocb);

            for (uint32_t j = 0; j < clen; ++j) {
                cb_wait_front(cb_tmp, onetile);
                reduce_tile(cb_tmp, cb_scaler, /*itile=*/0, /*itile_scaler=*/0, /*idst=*/0);
                cb_pop_front(cb_tmp, onetile);
            }

            tile_regs_commit();

            cb_reserve_back(ocb, onetile);
            tile_regs_wait();
            pack_tile(0, ocb);
            tile_regs_release();
            cb_push_back(ocb, onetile);
        }
    }

    reduce_uninit();
}
}  // namespace NAMESPACE
"""

writer_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr            = get_common_arg_val<uint32_t>(0);
    const uint32_t base_rows_per_core  = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_rows          = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x         = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y         = get_common_arg_val<uint32_t>(4);

    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t start_row = core_idx * base_rows_per_core + ((core_idx < extra_rows) ? core_idx : extra_rows);
    const uint32_t n_rows    = base_rows_per_core + ((core_idx < extra_rows) ? 1u : 0u);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    const uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(dst_args, dst_addr, tile_bytes);

    constexpr uint32_t onetile = 1;
    for (uint32_t i = 0; i < n_rows; ++i) {
        cb_wait_front(cb_out, onetile);
        const uint32_t l1_read_addr = get_read_ptr(cb_out);

        // Output tile id == row id (keepdim output has Wt_out = 1)
        noc_async_write_page(start_row + i, dst, l1_read_addr);
        noc_async_write_barrier();

        cb_pop_front(cb_out, onetile);
    }
}
"""


def _pack_bf16_to_u32_duplicated(value: float) -> int:
    """Pack float -> BF16 bits and duplicate into u32: (bf16 << 16) | bf16."""
    f32 = struct.pack(">f", float(value))
    bf16 = struct.unpack(">H", f32[:2])[0]
    return (bf16 << 16) | bf16


def _tile_size_bytes_for_dtype(dtype: ttnn.DataType) -> int:
    if dtype == ttnn.float32:
        return 32 * 32 * 4
    return 32 * 32 * 2  # bf16/fp16


def host(a: ttnn.Tensor, chunk_tiles: int = 8) -> ttnn.Tensor:
    # reference:
    #   x = ttnn.atan(a)
    #   return ttnn.mean(x, dim=-1)

    mesh_device = a.device()

    dims = [int(x) for x in a.shape]
    if len(dims) == 0:
        # scalar-like fallback
        out_keepdim_shape = [1]
        H = 1
        W = 1
        outer = 1
    elif len(dims) == 1:
        # [W] -> scalar-like; we produce one tile and do not squeeze to 0-d
        W = dims[0]
        H = 1
        outer = 1
        out_keepdim_shape = [1]
    else:
        H = dims[-2]
        W = dims[-1]
        outer = 1
        for d in dims[:-2]:
            outer *= d
        # keepdim=True physical output shape: [..., H, 1]
        out_keepdim_shape = dims[:-1] + [1]

    out_keepdim = ttnn.allocate_tensor_on_device(
        shape=ttnn.Shape(out_keepdim_shape),
        dtype=a.dtype,
        layout=ttnn.TILE_LAYOUT,
        mesh_device=mesh_device,
    )

    if W <= 0:
        return out_keepdim

    Ht = (H + 31) // 32
    Wt = (W + 31) // 32
    total_rows = outer * Ht  # one output tile per (outer, ht)

    if total_rows == 0 or Wt == 0:
        return out_keepdim

    grid = mesh_device.compute_with_storage_grid_size()
    total_cores = grid.x * grid.y
    base_rows_per_core = total_rows // total_cores
    extra_rows = total_rows % total_cores

    all_cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
    )

    chunk_tiles = max(1, int(chunk_tiles))
    chunk_tiles = min(chunk_tiles, 32)

    tile_size_bytes = _tile_size_bytes_for_dtype(a.dtype)
    page_size = tile_size_bytes

    # CB indices:
    #   0: input tiles
    #   1: tmp atan tiles (chunk buffer)
    #   2: scaler tile (bf16)
    #   3: accumulator tile between chunks
    #   16: output tiles (keepdim: Wt_out = 1)
    cb_in0_tiles = 4
    cb_tmp_tiles = chunk_tiles
    cb_scaler_tiles = 1
    cb_acc_tiles = 1
    cb_out_tiles = 2

    scaler_tile_bytes = 32 * 32 * 2  # generate_reduce_scaler emits BF16 tile

    cbs = [
        ttnn.CBDescriptor(
            total_size=cb_in0_tiles * tile_size_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=a.dtype, page_size=page_size)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=cb_tmp_tiles * tile_size_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=1, data_format=a.dtype, page_size=page_size)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=cb_scaler_tiles * scaler_tile_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=scaler_tile_bytes)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=cb_acc_tiles * tile_size_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=3, data_format=a.dtype, page_size=page_size)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=cb_out_tiles * tile_size_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=16, data_format=a.dtype, page_size=page_size)
            ],
        ),
    ]

    # mean over logical W (padding assumed 0, and atan(0)=0)
    scaler = 1.0 / float(W)
    scaler_packed = _pack_bf16_to_u32_duplicated(scaler)

    # Compile-time args
    reader_ct = [int(scaler_packed)] + ttnn.TensorAccessorArgs(a).get_compile_time_args()
    compute_ct = [int(chunk_tiles)]
    writer_ct = ttnn.TensorAccessorArgs(out_keepdim).get_compile_time_args()

    # Common runtime args
    reader_common = [a.buffer_address(), base_rows_per_core, extra_rows, grid.x, grid.y, Wt]
    compute_common = [base_rows_per_core, extra_rows, grid.x, grid.y, Wt]
    writer_common = [out_keepdim.buffer_address(), base_rows_per_core, extra_rows, grid.x, grid.y]

    compute_cfg = ttnn.ComputeConfigDescriptor()
    if a.dtype == ttnn.float32:
        compute_cfg.fp32_dest_acc_en = True

    reader_k = ttnn.KernelDescriptor(
        kernel_source=reader_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=[],
        common_runtime_args=reader_common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute_k = ttnn.KernelDescriptor(
        kernel_source=compute_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=[],
        common_runtime_args=compute_common,
        config=compute_cfg,
    )
    writer_k = ttnn.KernelDescriptor(
        kernel_source=writer_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=[],
        common_runtime_args=writer_common,
        config=ttnn.WriterConfigDescriptor(),
    )

    program = ttnn.ProgramDescriptor(kernels=[reader_k, compute_k, writer_k], semaphores=[], cbs=cbs)

    out_keepdim = ttnn.generic_op([a, out_keepdim], program)

    # Match keepdim=False for dim=-1 (rank reduces by 1).
    # NOTE: This is a metadata/view transform; the physical output was produced in keepdim form.
    if len(dims) >= 2:
        return ttnn.squeeze(out_keepdim, dim=-1)

    return out_keepdim