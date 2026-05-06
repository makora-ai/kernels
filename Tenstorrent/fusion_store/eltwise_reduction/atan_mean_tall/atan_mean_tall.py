# SPDX-License-Identifier: Apache-2.0
import struct
import ttnn


# --------------------------------------------------------------------------------------
# Reader: reads input tiles for this core into CB0, and generates mean scaler tile into CB2
# --------------------------------------------------------------------------------------
reader_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "dataflow_api.h"
#include "ttnn/cpp/ttnn/deprecated/tt_dnn/kernels/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    // Common runtime args
    const uint32_t src_addr                = get_common_arg_val<uint32_t>(0);
    const uint32_t base_out_tiles_per_core = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_out_tile_range    = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x             = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y             = get_common_arg_val<uint32_t>(4);
    const uint32_t Wt                      = get_common_arg_val<uint32_t>(5);  // input width in tiles

    // Compile-time args
    // 0: packed bf16 scaler (duplicated bf16 in u32), equals (1.0 / logical_W)
    constexpr uint32_t packed_bf16_scaler = get_compile_time_arg_val(0);
    constexpr auto src_ta_args = TensorAccessorArgs<1>();

    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    // Work split is in units of OUTPUT tiles (each output tile consumes Wt input tiles)
    const uint32_t start_out_tile =
        core_idx * base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? core_idx : extra_out_tile_range);
    const uint32_t n_out_tiles =
        base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? 1u : 0u);

    const uint32_t start_in_tile = start_out_tile * Wt;
    const uint32_t n_in_tiles = n_out_tiles * Wt;

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;

    // Generate reduction scaler once per core; compute will cb_wait_front(cb_scaler, 1) and keep it resident.
    generate_reduce_scaler(cb_scaler, packed_bf16_scaler);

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


# --------------------------------------------------------------------------------------
# Compute: fused atan + mean(dim=-1)
#   Phase per output tile:
#     1) Convert Wt raw tiles: atan(raw) -> CB1 (full tiles)
#     2) Reduce CB1 tiles across columns and across W tiles with scaler=1/W -> CB16 (one tile)
#
# Important: reduce_init/reduce_uninit are placed per-output-tile to avoid packer edge-mask
#            affecting the intermediate full-tile packing to CB1.
# --------------------------------------------------------------------------------------
compute_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

// ---- SFPU (atan) ----
#define SFPU_OP_TRIG_FAMILY_INCLUDE 1
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/sfpu_split_includes.h"
#include "compute_kernel_api/eltwise_unary/trigonometry.h"

// ---- Common / movement ----
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/tile_move_copy.h"

// ---- Reduction (mean = SUM with scaler=1/W) ----
#define REDUCE_OP  PoolType::SUM
#define REDUCE_DIM REDUCE_ROW
#include "compute_kernel_api/compute_kernel_hw_startup.h"
#include "compute_kernel_api/reduce.h"

#include "compute_kernel_api/reg_api.h"
#include "compute_kernel_api/pack.h"
#include "compute_kernel_api/cb_api.h"

#include "compute_kernel_api.h"

namespace NAMESPACE {
void MAIN {
    // Common runtime args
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

    constexpr uint32_t cb_in0    = tt::CBIndex::c_0;   // raw input tiles
    constexpr uint32_t cb_atan   = tt::CBIndex::c_1;   // atan output tiles (full tiles), per-row buffered
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;   // reduction scaler tile (bf16)
    constexpr uint32_t cb_out    = tt::CBIndex::c_16;  // reduced output tiles

    // HW startup for reduction path (we reduce from cb_atan to cb_out with cb_scaler)
    compute_kernel_hw_startup(cb_atan, cb_scaler, cb_out);

    // SFPU init (atan path): cb_in0 -> cb_atan
    init_sfpu(cb_in0, cb_atan);
    atan_tile_init();

    // Copy init for unpacking input tiles for SFPU
    copy_tile_init(cb_in0);

    // Wait for scaler tile produced by reader; keep it resident (do not pop)
    cb_wait_front(cb_scaler, 1);

    constexpr uint32_t onetile = 1;

    for (uint32_t out_t = 0; out_t < n_out_tiles; ++out_t) {
        // -------------------------
        // Phase 1: atan -> CB1 (Wt full tiles)
        // -------------------------
        for (uint32_t wt = 0; wt < Wt; ++wt) {
            cb_wait_front(cb_in0, onetile);
            cb_reserve_back(cb_atan, onetile);

            tile_regs_acquire();

            copy_tile(cb_in0, 0, 0);
            atan_tile(0);

            tile_regs_commit();
            tile_regs_wait();

            pack_tile(0, cb_atan);

            tile_regs_release();

            cb_pop_front(cb_in0, onetile);
            cb_push_back(cb_atan, onetile);
        }

        // -------------------------
        // Phase 2: reduce across W (Wt tiles) -> CB16 (one reduced tile)
        // NOTE: reduce_init sets packer edge mask; reduce_uninit clears it.
        // -------------------------
        reduce_init(cb_atan, cb_scaler, cb_out);

        tile_regs_acquire();
        for (uint32_t wt = 0; wt < Wt; ++wt) {
            cb_wait_front(cb_atan, onetile);
            reduce_tile(cb_atan, cb_scaler, /*itile=*/0, /*itile_scaler=*/0, /*idst=*/0);
            cb_pop_front(cb_atan, onetile);
        }
        tile_regs_commit();

        cb_reserve_back(cb_out, onetile);
        tile_regs_wait();
        pack_tile(/*ifrom_dst=*/0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, onetile);

        reduce_uninit();

        // Re-init copy path in case reduce_init modified unpacker configuration.
        // (Safer than relying on implicit state across mixed ops.)
        copy_tile_init(cb_in0);
    }
}
}  // namespace NAMESPACE
"""


# --------------------------------------------------------------------------------------
# Writer: writes output tiles from CB16 to DRAM
# --------------------------------------------------------------------------------------
writer_kernel_src = r"""
// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    // Common runtime args
    const uint32_t dst_addr                = get_common_arg_val<uint32_t>(0);
    const uint32_t base_out_tiles_per_core = get_common_arg_val<uint32_t>(1);
    const uint32_t extra_out_tile_range    = get_common_arg_val<uint32_t>(2);
    const uint32_t grid_size_x             = get_common_arg_val<uint32_t>(3);
    const uint32_t grid_size_y             = get_common_arg_val<uint32_t>(4);

    constexpr auto dst_ta_args = TensorAccessorArgs<0>();

    const uint32_t my_x = get_absolute_logical_x();
    const uint32_t my_y = get_absolute_logical_y();
    const uint32_t core_idx = my_x + my_y * grid_size_x;

    const uint32_t start_out_tile =
        core_idx * base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? core_idx : extra_out_tile_range);
    const uint32_t n_out_tiles =
        base_out_tiles_per_core + ((core_idx < extra_out_tile_range) ? 1u : 0u);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t onetile = 1;

    const uint32_t tile_bytes = get_tile_size(cb_out);
    auto dst = TensorAccessor(dst_ta_args, dst_addr, tile_bytes);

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
    """Pack float -> BF16 (truncate), duplicated into both halves of a u32."""
    f32 = struct.pack(">f", float(x))
    bf16 = struct.unpack(">H", f32[:2])[0]
    return (bf16 << 16) | bf16


def host(a: ttnn.Tensor) -> ttnn.Tensor:
    # This custom kernel expects TILE_LAYOUT.
    if a.layout != ttnn.TILE_LAYOUT:
        raise RuntimeError("Expected TILE_LAYOUT input for fused atan+mean kernel")

    if len(a.shape) < 1:
        raise RuntimeError("Invalid input rank")

    shape = [int(x) for x in a.shape]

    # Interpret tensors as (..., H, W) for tiling; for rank-1 treat as (1, W)
    if len(shape) == 1:
        H = 1
        W = shape[0]
        prefix = []
    else:
        H = shape[-2]
        W = shape[-1]
        prefix = shape[:-2]

    if W <= 0:
        raise RuntimeError("mean(dim=-1) requires W > 0")

    Ht = (H + 31) // 32
    Wt = (W + 31) // 32

    NC = 1
    for d in prefix:
        NC *= int(d)

    # Keepdim=True output shape: (..., H, 1) (or [1,1] for rank-1 treated as [1,W])
    if len(shape) == 1:
        out_keepdim_shape = [1, 1]
    else:
        out_keepdim_shape = shape[:-1] + [1]

    device = a.device()
    out_keepdim = ttnn.allocate_tensor_on_device(
        shape=ttnn.Shape(out_keepdim_shape),
        dtype=a.dtype,
        layout=ttnn.TILE_LAYOUT,
        mesh_device=device,
    )

    # Work split by OUTPUT tiles (NC * Ht)
    num_out_tiles = NC * Ht

    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
    )
    total_cores = grid.x * grid.y
    base_out_tiles_per_core = num_out_tiles // total_cores
    extra_out_tile_range = num_out_tiles % total_cores

    # Tile sizes
    if a.dtype == ttnn.float32:
        tile_bytes = 32 * 32 * 4
    elif a.dtype == ttnn.bfloat16:
        tile_bytes = 32 * 32 * 2
    else:
        raise RuntimeError("Supported dtypes: bfloat16, float32")

    scaler_tile_bytes = 32 * 32 * 2  # generate_reduce_scaler emits BF16 tiles

    # CB indices
    cb_in0 = 0
    cb_atan = 1
    cb_scaler = 2
    cb_out = 16

    # CB sizes:
    # - cb_in0: small streaming buffer
    # - cb_atan: must hold Wt tiles for one output tile reduction
    # - cb_scaler: 1 tile
    # - cb_out: small buffer
    cb_in0_tiles = 4
    cb_atan_tiles = max(2, Wt)
    cb_out_tiles = 2

    cb_in0_desc = ttnn.CBDescriptor(
        total_size=cb_in0_tiles * tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_in0, data_format=a.dtype, page_size=tile_bytes)],
    )
    cb_atan_desc = ttnn.CBDescriptor(
        total_size=cb_atan_tiles * tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_atan, data_format=a.dtype, page_size=tile_bytes)],
    )
    cb_scaler_desc = ttnn.CBDescriptor(
        total_size=1 * scaler_tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cb_scaler, data_format=ttnn.bfloat16, page_size=scaler_tile_bytes)
        ],
    )
    cb_out_desc = ttnn.CBDescriptor(
        total_size=cb_out_tiles * tile_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=a.dtype, page_size=tile_bytes)],
    )

    # Mean scale = 1 / logical W (NOT padded)
    packed_scaler = _pack_two_bf16_in_u32(1.0 / float(W))

    # Compile-time args
    reader_ct_args = [packed_scaler] + ttnn.TensorAccessorArgs(a).get_compile_time_args()
    writer_ct_args = ttnn.TensorAccessorArgs(out_keepdim).get_compile_time_args()

    # Common runtime args
    reader_common_rt_args = [
        a.buffer_address(),
        base_out_tiles_per_core,
        extra_out_tile_range,
        grid.x,
        grid.y,
        Wt,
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
        cbs=[cb_in0_desc, cb_atan_desc, cb_scaler_desc, cb_out_desc],
    )

    out_keepdim = ttnn.generic_op([a, out_keepdim], program)

    # Match ttnn.mean(..., dim=-1) default keepdim=False behavior.
    # This is a metadata op; the computed data is already in out_keepdim.
    return ttnn.squeeze(out_keepdim, dim=-1)