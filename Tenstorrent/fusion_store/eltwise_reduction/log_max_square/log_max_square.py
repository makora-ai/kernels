# SPDX-License-Identifier: Apache-2.0
import struct
import ttnn

# --------------------------------------------------------------------------------------------------
# Reader kernel:
#  - Generates reduce scaler tile in CB2 (bf16)
#  - Streams input tiles (tile-id order, W-contiguous) into CB0
#  - Masks padded columns in the last W-tile of each row with MIN_POS (so log -> large negative),
#    preventing padded zeros from becoming 0 after log (SFPU log may clamp zeros).
# --------------------------------------------------------------------------------------------------
reader_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "dataflow_api.h"
#include "ttnn/cpp/ttnn/deprecated/tt_dnn/kernels/dataflow/generate_reduce_scaler.hpp"

static inline void mask_last_tile_cols_with_min_pos(uint32_t l1_addr, uint32_t valid_cols, uint32_t elem_bytes) {
    if (valid_cols >= 32) {
        return;
    }

    const uint32_t col_start = valid_cols;

    if (elem_bytes == 2) {
        // BF16 min positive NORMAL = 2^-126 => 0x0080
        constexpr uint16_t min_pos_bf16 = 0x0080;
        volatile tt_l1_ptr uint16_t* ptr = (volatile tt_l1_ptr uint16_t*)(l1_addr);

        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = col_start; c < 32; ++c) {
                const uint32_t face = (r >> 4) * 2 + (c >> 4);        // 0..3
                const uint32_t idx_in_face = (r & 15) * 16 + (c & 15);// 0..255
                const uint32_t idx = face * 256 + idx_in_face;         // 0..1023
                ptr[idx] = min_pos_bf16;
            }
        }
    } else {
        // FP32 min positive NORMAL = 2^-126 => 0x00800000
        constexpr uint32_t min_pos_fp32 = 0x00800000;
        volatile tt_l1_ptr uint32_t* ptr = (volatile tt_l1_ptr uint32_t*)(l1_addr);

        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = col_start; c < 32; ++c) {
                const uint32_t face = (r >> 4) * 2 + (c >> 4);
                const uint32_t idx_in_face = (r & 15) * 16 + (c & 15);
                const uint32_t idx = face * 256 + idx_in_face;
                ptr[idx] = min_pos_fp32;
            }
        }
    }
}

void kernel_main() {
    // Common runtime args
    const uint32_t src_addr                = get_common_arg_val<uint32_t>(0);
    const uint32_t base_out_tiles_per_core = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_out_tile_range    = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x             = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y             = get_common_arg_val<uint32_t>(4);
    const uint32_t Wt                      = get_common_arg_val<uint32_t>(5);  // input width in tiles
    const uint32_t W_mod_32                = get_common_arg_val<uint32_t>(6);  // logical W % 32 (0 means full tile)

    // Compile-time args:
    //   CT[0] = packed bf16 scaler (two bf16 in u32)
    //   CT[1..] = TensorAccessorArgs(a)
    constexpr uint32_t packed_bf16_scaler = get_compile_time_arg_val(0);
    constexpr auto src_ta_args            = TensorAccessorArgs<1>();

    // Core/work split (in units of OUTPUT tiles)
    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t start_out_tile =
        core_idx * base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? core_idx : extra_out_tile_range);
    const uint32_t n_out_tiles =
        base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? 1u : 0u);

    // Each OUTPUT tile consumes Wt INPUT tiles
    const uint32_t start_in_tile = start_out_tile * Wt;
    const uint32_t n_in_tiles = n_out_tiles * Wt;

    constexpr uint32_t cb_in0    = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;

    // Generate reduce scaler tile once per core in CB2
    generate_reduce_scaler(cb_scaler, packed_bf16_scaler);

    const uint32_t tile_bytes = get_tile_size(cb_in0);
    const uint32_t elem_bytes = tile_bytes >> 10;  // 2048->2, 4096->4

    auto src = TensorAccessor(src_ta_args, src_addr, tile_bytes);

    constexpr uint32_t onetile = 1;
    for (uint32_t t = 0; t < n_in_tiles; ++t) {
        cb_reserve_back(cb_in0, onetile);
        const uint32_t l1_write_addr = get_write_ptr(cb_in0);

        noc_async_read_page(start_in_tile + t, src, l1_write_addr);
        noc_async_read_barrier();

        // Mask padded columns in the last tile of each row
        if (W_mod_32 != 0) {
            const uint32_t wti = (Wt == 0) ? 0 : (t % Wt);
            if (wti == (Wt - 1)) {
                mask_last_tile_cols_with_min_pos(l1_write_addr, W_mod_32, elem_bytes);
            }
        }

        cb_push_back(cb_in0, onetile);
    }
}
"""

# --------------------------------------------------------------------------------------------------
# Compute kernel: fused log + max(dim=-1)
#
# Plan:
#   - CB0: input tiles, streamed W-contiguous per output-row-tile
#   - CB1: staging for full log tiles (chunked)
#   - CB2: reduce scaler tile (bf16) from reader
#   - CB3: accumulator for reduced-vector tile across chunks (same dtype as input/output)
#   - CB16: output (keepdim=True => [..., H, 1] => 1 tile column)
#
# Chunking:
#   - Produce CHUNK_TILES log tiles into CB1 with normal packer state
#   - reduce_init/reduce_tile over CB1 => chunk max reduced-vector in DST0
#   - Pack DST0 to CB3 for first chunk, otherwise load CB3 to DST1 and binary_max with DST0
#   - reduce_uninit() after each chunk to restore full-tile packing for the next chunk's log tiles
# --------------------------------------------------------------------------------------------------
compute_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#define REDUCE_OP  PoolType::MAX
#define REDUCE_DIM REDUCE_ROW

// Ensure SFPU log implementation is available
#define SFPU_OP_LOG_INCLUDE 1

#include "compute_kernel_api/common.h"
#include "compute_kernel_api/compute_kernel_hw_startup.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/pack.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/binary_max_min.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/reg_api.h"
#include "compute_kernel_api.h"

namespace NAMESPACE {
void MAIN {
    // Common runtime args
    const uint32_t base_out_tiles_per_core = get_common_arg_val<uint32_t>(0);
    const uint32_t extra_out_tile_range    = get_common_arg_val<uint32_t>(1);
    const uint32_t grid_size_x             = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_y             = get_common_arg_val<uint32_t>(3);
    const uint32_t Wt                      = get_common_arg_val<uint32_t>(4);  // input width in tiles

    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t n_out_tiles =
        base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? 1u : 0u);

    constexpr uint32_t cb_in0    = tt::CBIndex::c_0;   // input
    constexpr uint32_t cb_log    = tt::CBIndex::c_1;   // full log tiles (chunk buffer)
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;   // reduce scaler (bf16)
    constexpr uint32_t cb_accum  = tt::CBIndex::c_3;   // reduced-vector accumulator tile
    constexpr uint32_t cb_out    = tt::CBIndex::c_16;  // output tiles (keepdim=True)

    constexpr uint32_t CHUNK_TILES = 2;
    constexpr uint32_t onetile = 1;

    compute_kernel_hw_startup(cb_in0, cb_scaler, cb_out);

    // SFPU init for log
    init_sfpu(cb_in0, cb_log);
    log_tile_init();

    // SFPU binary max for combining reduced-vector tiles across chunks
    binary_max_tile_init();

    // Scaler tile produced by reader (we never pop it)
    cb_wait_front(cb_scaler, 1);

    for (uint32_t out_t = 0; out_t < n_out_tiles; ++out_t) {
        bool first_chunk = true;
        uint32_t wt_done = 0;

        while (wt_done < Wt) {
            uint32_t chunk_tiles = CHUNK_TILES;
            const uint32_t remaining = Wt - wt_done;
            if (chunk_tiles > remaining) {
                chunk_tiles = remaining;
            }

            // ----------------------------
            // Stage A: produce full log tiles into CB1 (requires normal full-tile packing)
            // ----------------------------
            copy_tile_init(tt::CBIndex::c_0);

            for (uint32_t j = 0; j < chunk_tiles; ++j) {
                cb_wait_front(cb_in0, onetile);
                cb_reserve_back(cb_log, onetile);

                tile_regs_acquire();

                // CB0 -> DST0 -> log -> pack full tile to CB1
                copy_tile(cb_in0, 0, 0);
                log_tile(0);

                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_log);
                tile_regs_release();

                cb_pop_front(cb_in0, onetile);
                cb_push_back(cb_log, onetile);
            }

            // ----------------------------
            // Stage B: reduce chunk tiles in CB1 into reduced-vector in DST0
            // ----------------------------
            reduce_init(cb_log, cb_scaler, cb_accum);

            tile_regs_acquire();

            for (uint32_t j = 0; j < chunk_tiles; ++j) {
                cb_wait_front(cb_log, onetile);
                reduce_tile(cb_log, cb_scaler, /*itile=*/0, /*itile_scaler=*/0, /*idst=*/0);
                cb_pop_front(cb_log, onetile);
            }

            if (first_chunk) {
                // Store first chunk reduced-vector into CB3
                tile_regs_commit();

                cb_reserve_back(cb_accum, onetile);
                tile_regs_wait();
                pack_tile(0, cb_accum);
                tile_regs_release();
                cb_push_back(cb_accum, onetile);

                first_chunk = false;
            } else {
                // accum = max(accum, chunk_reduced)
                copy_tile_init(tt::CBIndex::c_3);
                cb_wait_front(cb_accum, onetile);
                copy_tile(cb_accum, 0, 1);  // DST1 = accum

                // DST1 = max(DST1, DST0)
                binary_max_tile(/*idst0=*/1, /*idst1=*/0, /*odst=*/1);

                tile_regs_commit();

                cb_pop_front(cb_accum, onetile);
                cb_reserve_back(cb_accum, onetile);

                tile_regs_wait();
                pack_tile(1, cb_accum);
                tile_regs_release();
                cb_push_back(cb_accum, onetile);
            }

            // Restore full-tile packing mode for next chunk's log tiles
            reduce_uninit();

            wt_done += chunk_tiles;
        }

        // Emit accumulator to output CB16
        copy_tile_init(tt::CBIndex::c_3);
        cb_wait_front(cb_accum, onetile);
        cb_reserve_back(cb_out, onetile);

        tile_regs_acquire();
        copy_tile(cb_accum, 0, 0);
        tile_regs_commit();

        cb_pop_front(cb_accum, onetile);

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_push_back(cb_out, onetile);
    }
}
}  // namespace NAMESPACE
"""

# --------------------------------------------------------------------------------------------------
# Writer kernel: drain CB16 to output tensor in DRAM
# --------------------------------------------------------------------------------------------------
writer_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr                = get_common_arg_val<uint32_t>(0);
    const uint32_t base_out_tiles_per_core = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_out_tile_range    = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x             = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y             = get_common_arg_val<uint32_t>(4);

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


def _pack_two_bf16_in_u32(x: float) -> int:
    f32 = struct.pack(">f", float(x))
    bf16 = struct.unpack(">H", f32[:2])[0]
    return (bf16 << 16) | bf16


def host(a: ttnn.Tensor) -> ttnn.Tensor:
    """
    Fused manual implementation of:
        x = ttnn.log(a)
        y = ttnn.max(x, dim=-1)   # keepdim=False

    Kernel produces keepdim=True output [..., H, 1] (tile-friendly), then we squeeze dim=-1.
    """
    if a.layout != ttnn.TILE_LAYOUT:
        raise RuntimeError("This custom op supports TILE_LAYOUT only")
    if a.dtype not in (ttnn.bfloat16, ttnn.float32):
        raise RuntimeError("This custom op supports only bfloat16 and float32")
    shape = list(a.shape)
    if len(shape) < 2:
        raise RuntimeError("reference requires rank >= 2 (reduces dim=-1)")

    H = int(shape[-2])
    W = int(shape[-1])
    if W <= 0:
        raise RuntimeError("dim=-1 size must be > 0")

    Ht = (H + 31) // 32
    Wt = (W + 31) // 32
    W_mod_32 = W & 31  # 0 means full last tile

    # Keepdim=True output shape
    out_keepdim_shape = shape[:-1] + [1]
    out_keepdim = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_keepdim_shape),
        a.dtype,
        ttnn.TILE_LAYOUT,
        a.device(),  # positional mesh_device
    )

    device = a.device()
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
    )

    # Output tiles = NC * Ht (output width in tiles = 1)
    NC = 1
    for d in shape[:-2]:
        NC *= int(d)
    num_out_tiles = NC * Ht
    if num_out_tiles == 0:
        return ttnn.squeeze(out_keepdim, dim=-1)

    total_cores = grid.x * grid.y
    base_out_tiles_per_core = num_out_tiles // total_cores
    extra_out_tile_range = num_out_tiles % total_cores

    def tile_size_bytes(dtype):
        return 32 * 32 * (4 if dtype == ttnn.float32 else 2)

    in_tile_bytes = tile_size_bytes(a.dtype)
    out_tile_bytes = tile_size_bytes(a.dtype)
    scaler_tile_bytes = 32 * 32 * 2  # reduce scaler is BF16

    cb_in0 = 0
    cb_log = 1
    cb_scaler = 2
    cb_accum = 3
    cb_out = 16

    # CB sizes
    cb_in0_desc = ttnn.CBDescriptor(
        total_size=4 * in_tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_in0, data_format=a.dtype, page_size=in_tile_bytes)],
    )
    cb_log_desc = ttnn.CBDescriptor(
        total_size=2 * in_tile_bytes,  # CHUNK_TILES=2
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_log, data_format=a.dtype, page_size=in_tile_bytes)],
    )
    cb_scaler_desc = ttnn.CBDescriptor(
        total_size=1 * scaler_tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cb_scaler, data_format=ttnn.bfloat16, page_size=scaler_tile_bytes)
        ],
    )
    cb_accum_desc = ttnn.CBDescriptor(
        total_size=1 * out_tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cb_accum, data_format=a.dtype, page_size=out_tile_bytes)
        ],
    )
    cb_out_desc = ttnn.CBDescriptor(
        total_size=2 * out_tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=a.dtype, page_size=out_tile_bytes)],
    )

    packed_scaler = _pack_two_bf16_in_u32(1.0)  # MAX scaler

    reader_ct_args = [packed_scaler]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    writer_ct_args = ttnn.TensorAccessorArgs(out_keepdim).get_compile_time_args()

    reader_common_rt_args = [
        a.buffer_address(),
        base_out_tiles_per_core,
        extra_out_tile_range,
        grid.x,
        grid.y,
        Wt,
        W_mod_32,
    ]
    compute_common_rt_args = [
        base_out_tiles_per_core,
        extra_out_tile_range,
        grid.x,
        grid.y,
        Wt,
    ]
    writer_common_rt_args = [
        out_keepdim.buffer_address(),
        base_out_tiles_per_core,
        extra_out_tile_range,
        grid.x,
        grid.y,
    ]

    compute_cfg = ttnn.ComputeConfigDescriptor()
    if a.dtype == ttnn.float32:
        compute_cfg.fp32_dest_acc_en = True

    reader_k = ttnn.KernelDescriptor(
        kernel_source=reader_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        runtime_args=[],
        common_runtime_args=reader_common_rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute_k = ttnn.KernelDescriptor(
        kernel_source=compute_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=[],
        runtime_args=[],
        common_runtime_args=compute_common_rt_args,
        config=compute_cfg,
    )
    writer_k = ttnn.KernelDescriptor(
        kernel_source=writer_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        runtime_args=[],
        common_runtime_args=writer_common_rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    program = ttnn.ProgramDescriptor(
        kernels=[reader_k, compute_k, writer_k],
        semaphores=[],
        cbs=[cb_in0_desc, cb_log_desc, cb_scaler_desc, cb_accum_desc, cb_out_desc],
    )

    out_keepdim = ttnn.generic_op([a, out_keepdim], program)
    return ttnn.squeeze(out_keepdim, dim=-1)