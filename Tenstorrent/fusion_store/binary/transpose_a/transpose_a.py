import ttnn

# Version 23: matmul(A^T, B) with fused transpose + optimized reads
# v10: host-side transpose + matmul_tiles + fp32 (0.77x geo mean)
# v20: exact competition kernel (0.68x geo mean)
# v21: Fuse transpose via transpose_wh_tile in compute kernel (0.94x geo mean)
# v22: LoFi math fidelity - CLOSE MISS, 96.6% passing on large shapes
# v23: Switch LoFi -> HiFi2 for better precision while keeping speed

reader_kernel_src = """
// Reader: For each output tile C[b,kt,nt] = sum_mt A[b,mt,kt]^T * B[b,mt,nt]
// A is in ORIGINAL layout: (..., M, K) in tiles (Mt, Kt)
// B is in layout: (..., M, N) in tiles (Mt, Nt)
// For each output tile, reads Mt pairs of (A_tile, B_tile)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    // Common runtime args: buffer addresses + work distribution
    uint32_t a_addr        = get_common_arg_val<uint32_t>(0);
    uint32_t b_addr        = get_common_arg_val<uint32_t>(1);
    uint32_t base_tiles    = get_common_arg_val<uint32_t>(2);
    uint32_t extra_range   = get_common_arg_val<uint32_t>(3);
    uint32_t grid_size_x   = get_common_arg_val<uint32_t>(4);
    uint32_t grid_size_y   = get_common_arg_val<uint32_t>(5);

    // Compile-time args: dimensions and CB indices
    constexpr uint32_t num_batches   = get_compile_time_arg_val(0);
    constexpr uint32_t Mt            = get_compile_time_arg_val(1);
    constexpr uint32_t Kt            = get_compile_time_arg_val(2);
    constexpr uint32_t Nt            = get_compile_time_arg_val(3);
    constexpr uint32_t cb_a          = get_compile_time_arg_val(4);
    constexpr uint32_t cb_b          = get_compile_time_arg_val(5);
    constexpr uint32_t num_out_tiles = get_compile_time_arg_val(6);

    // TensorAccessor compile-time args for A and B
    constexpr auto a_acc_args = TensorAccessorArgs<7>();
    constexpr auto b_acc_args = TensorAccessorArgs<a_acc_args.next_compile_time_args_offset()>();

    const uint32_t a_tile_bytes = get_tile_size(cb_a);
    const uint32_t b_tile_bytes = get_tile_size(cb_b);
    const auto a_accessor = TensorAccessor(a_acc_args, a_addr, a_tile_bytes);
    const auto b_accessor = TensorAccessor(b_acc_args, b_addr, b_tile_bytes);

    // Kernel-side work distribution
    uint32_t core_x = get_absolute_logical_x();
    uint32_t core_y = get_absolute_logical_y();
    uint32_t core_id = core_y * grid_size_x + core_x;

    uint32_t start_tile, end_tile;
    if (core_id < extra_range) {
        start_tile = core_id * (base_tiles + 1);
        end_tile = start_tile + base_tiles + 1;
    } else {
        start_tile = extra_range * (base_tiles + 1) + (core_id - extra_range) * base_tiles;
        end_tile = start_tile + base_tiles;
    }
    if (end_tile > num_out_tiles) end_tile = num_out_tiles;

    // For each output tile C[b,kt,nt], read Mt pairs of A and B tiles
    for (uint32_t out_tile = start_tile; out_tile < end_tile; out_tile++) {
        // Decompose linear output tile index -> (batch, kt, nt)
        uint32_t remaining = out_tile;
        uint32_t nt = remaining % Nt;
        remaining /= Nt;
        uint32_t kt = remaining % Kt;
        uint32_t b_idx = remaining / Kt;

        uint32_t a_base = b_idx * (Mt * Kt) + kt;  // A[b, 0, kt]
        uint32_t b_base = b_idx * (Mt * Nt) + nt;   // B[b, 0, nt]

        for (uint32_t mt = 0; mt < Mt; mt++) {
            uint32_t a_tile_id = a_base + mt * Kt;
            uint32_t b_tile_id = b_base + mt * Nt;

            // Read both A and B tiles, issue both reads before barrier
            cb_reserve_back(cb_a, 1);
            cb_reserve_back(cb_b, 1);
            uint32_t a_wr = get_write_ptr(cb_a);
            uint32_t b_wr = get_write_ptr(cb_b);
            noc_async_read_tile(a_tile_id, a_accessor, a_wr);
            noc_async_read_tile(b_tile_id, b_accessor, b_wr);
            noc_async_read_barrier();
            cb_push_back(cb_a, 1);
            cb_push_back(cb_b, 1);
        }
    }
}
"""

compute_kernel_src = """
// Compute: C[b,kt,nt] = sum_mt transpose(A[b,mt,kt]) * B[b,mt,nt]
// For each output tile:
//   1. For each mt: transpose A tile from cb_a -> cb_at (staging)
//   2. For each mt: matmul cb_at tile with cb_b tile, accumulating in dst[0]
//   3. Pack accumulated result to cb_out
//
// Phase 1 and Phase 2 are interleaved per mt to avoid large CB allocation.
// transpose_wh_tile needs its own acquire/commit/wait/release block.
// matmul accumulation happens in a single acquire block across all mt.
//
// CORRECTION: We can't interleave because matmul needs a single acquire block.
// Instead, for each mt we: transpose A->cb_at, then let it accumulate.
// The trick: reader pushes (A,B) pairs. We transpose each A immediately
// and buffer in cb_at. But cb_at would need Mt slots which is too much L1.
//
// FINAL APPROACH: Process one mt at a time within a single matmul acquire block.
// For each mt:
//   - Wait for A in cb_a, transpose to cb_at (outside matmul acquire - NO!)
//
// Actually, transpose_wh_tile operates on DST registers. Let me re-read the API.
// transpose_wh_tile(in_cb, in_tile_idx, dst_idx) - reads from CB, writes to DST.
// Then we pack from DST to cb_at.
//
// So the flow per mt within the matmul accumulation loop:
//   1. Save current matmul accumulation (if any) - IMPOSSIBLE, dst is shared
//
// The only way is to pre-transpose all A tiles into cb_at BEFORE starting matmul.
// Reader sends: Mt A tiles, then Mt B tiles (two phases)
// BUT: reader sends interleaved (A,B) pairs to avoid CB overflow.
//
// SOLUTION: Use a SEPARATE CB buffering approach.
// Reader sends (A,B) pairs. Compute transposes A to cb_at one at a time,
// and leaves B in cb_b. After ALL Mt transpositions, do the matmul loop.
// This requires cb_at to hold Mt tiles and cb_b to hold Mt tiles.
// For 2048x2048: Mt=64, that's 64*2KB = 128KB per CB, 256KB total.
// L1 is ~1.5MB so this fits (with room for other CBs).
//
// But the reader pushes A and B interleaved. Compute reads A from cb_a
// and transposes to cb_at. B stays in cb_b. Reader is blocked when cb_b
// is full (Mt slots). If Mt <= cb_b_slots, no deadlock.
// We set cb_b total_size = Mt * tile_size and cb_at total_size = Mt * tile_size.

#include <cstdint>
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/transpose_wh.h"
#include "compute_kernel_api.h"

namespace NAMESPACE {
void MAIN {
    constexpr uint32_t num_batches   = get_compile_time_arg_val(0);
    constexpr uint32_t Mt            = get_compile_time_arg_val(1);
    constexpr uint32_t Kt            = get_compile_time_arg_val(2);
    constexpr uint32_t Nt            = get_compile_time_arg_val(3);
    constexpr uint32_t cb_a          = get_compile_time_arg_val(4);
    constexpr uint32_t cb_b          = get_compile_time_arg_val(5);
    constexpr uint32_t cb_out        = get_compile_time_arg_val(6);
    constexpr uint32_t cb_at         = get_compile_time_arg_val(7);
    constexpr uint32_t num_out_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t base_tiles    = get_compile_time_arg_val(9);
    constexpr uint32_t extra_range   = get_compile_time_arg_val(10);
    constexpr uint32_t grid_size_x   = get_compile_time_arg_val(11);

    uint32_t core_x = get_absolute_logical_x();
    uint32_t core_y = get_absolute_logical_y();
    uint32_t core_id = core_y * grid_size_x + core_x;

    uint32_t start_tile, end_tile;
    if (core_id < extra_range) {
        start_tile = core_id * (base_tiles + 1);
        end_tile = start_tile + base_tiles + 1;
    } else {
        start_tile = extra_range * (base_tiles + 1) + (core_id - extra_range) * base_tiles;
        end_tile = start_tile + base_tiles;
    }
    if (end_tile > num_out_tiles) end_tile = num_out_tiles;

    // Initialize transpose and matmul
    transpose_wh_init(cb_a, cb_at);
    mm_init(cb_at, cb_b, cb_out);

    for (uint32_t out_tile = start_tile; out_tile < end_tile; out_tile++) {
        // Phase 1: Transpose all Mt A tiles from cb_a -> cb_at
        // Reader pushes (A,B) pairs, so we consume A from cb_a and
        // leave B in cb_b (which has Mt slots to buffer them all)
        for (uint32_t mt = 0; mt < Mt; mt++) {
            // Wait for the A tile from the (A,B) pair
            cb_wait_front(cb_a, 1);
            cb_reserve_back(cb_at, 1);

            // Transpose A tile: read from cb_a, transpose in DST, pack to cb_at
            tile_regs_acquire();
            transpose_wh_init_short(cb_a);
            transpose_wh_tile(cb_a, 0, 0);
            tile_regs_commit();

            tile_regs_wait();
            pack_tile(0, cb_at);
            tile_regs_release();

            cb_push_back(cb_at, 1);
            cb_pop_front(cb_a, 1);

            // The B tile is also pushed by reader; just let it accumulate in cb_b
            // (cb_b has Mt slots so it can hold all of them)
        }

        // Phase 2: Matmul all Mt transposed-A tiles with B tiles
        // All matmul_tiles calls accumulate into dst[0]
        mm_init_short(cb_at, cb_b);
        tile_regs_acquire();
        for (uint32_t mt = 0; mt < Mt; mt++) {
            cb_wait_front(cb_at, 1);
            cb_wait_front(cb_b, 1);
            matmul_tiles(cb_at, cb_b, 0, 0, 0);
            cb_pop_front(cb_at, 1);
            cb_pop_front(cb_b, 1);
        }
        tile_regs_commit();

        // Pack accumulated result
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
} // namespace NAMESPACE
"""

writer_kernel_src = """
// Writer: writes output tiles from cb_out to DRAM
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t out_addr      = get_common_arg_val<uint32_t>(0);
    uint32_t base_tiles    = get_common_arg_val<uint32_t>(1);
    uint32_t extra_range   = get_common_arg_val<uint32_t>(2);
    uint32_t grid_size_x   = get_common_arg_val<uint32_t>(3);
    uint32_t grid_size_y   = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t num_out_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out        = get_compile_time_arg_val(1);

    constexpr auto out_acc_args = TensorAccessorArgs<2>();
    const uint32_t out_tile_bytes = get_tile_size(cb_out);
    const auto out_accessor = TensorAccessor(out_acc_args, out_addr, out_tile_bytes);

    uint32_t core_x = get_absolute_logical_x();
    uint32_t core_y = get_absolute_logical_y();
    uint32_t core_id = core_y * grid_size_x + core_x;

    uint32_t start_tile, end_tile;
    if (core_id < extra_range) {
        start_tile = core_id * (base_tiles + 1);
        end_tile = start_tile + base_tiles + 1;
    } else {
        start_tile = extra_range * (base_tiles + 1) + (core_id - extra_range) * base_tiles;
        end_tile = start_tile + base_tiles;
    }
    if (end_tile > num_out_tiles) end_tile = num_out_tiles;

    for (uint32_t out_tile = start_tile; out_tile < end_tile; out_tile++) {
        cb_wait_front(cb_out, 1);
        uint32_t rd = get_read_ptr(cb_out);
        noc_async_write_tile(out_tile, out_accessor, rd);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
"""


def host(a: ttnn.Tensor, b: ttnn.Tensor) -> ttnn.Tensor:
    """
    Computes matmul(A^T, B) using custom TT-Metalium kernels.
    Strategy: read A in original layout, transpose tiles in compute kernel
    via transpose_wh_tile, then matmul with B.
    A shape (..., M, K), B shape (..., M, N).
    Output: (..., K, N).
    """
    device = a.device()

    # No host-side transpose! A is read in original layout.
    shape_a = list(a.shape)   # (..., M, K)
    shape_b = list(b.shape)   # (..., M, N)

    M_dim = shape_a[-2]
    K_dim = shape_a[-1]
    N_dim = shape_b[-1]

    batch_dims = shape_a[:-2]
    num_batches = 1
    for d in batch_dims:
        num_batches *= d

    # Tile dimensions (each tile is 32x32)
    Mt = M_dim // 32  # inner dim tiles (reduction)
    Kt = K_dim // 32  # output row tiles
    Nt = N_dim // 32  # output col tiles

    # Output shape: (..., K, N)
    out_shape = list(batch_dims) + [K_dim, N_dim]
    total_out_tiles = num_batches * Kt * Nt

    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
    )

    # Grid setup
    grid = device.compute_with_storage_grid_size()
    max_cores = grid.x * grid.y
    num_cores = min(max_cores, total_out_tiles)
    grid_x = min(grid.x, num_cores)
    grid_y = (num_cores + grid_x - 1) // grid_x
    num_cores = grid_x * grid_y

    base_tiles_per_core = total_out_tiles // num_cores
    extra = total_out_tiles % num_cores

    all_cores = ttnn.CoreRangeSet([
        ttnn.CoreRange(
            ttnn.CoreCoord(0, 0),
            ttnn.CoreCoord(grid_x - 1, grid_y - 1),
        )
    ])

    # CB indices
    cb_a = 0    # raw A tiles from DRAM
    cb_b = 1    # B tiles from DRAM
    cb_at = 2   # transposed A tiles (staging)
    cb_out = 16 # output tiles

    tile_size_bf16 = 2 * 32 * 32  # 2048 bytes

    # CB sizes:
    # cb_a: double-buffered (2 tiles) for reader/compute overlap
    # cb_b: Mt tiles to buffer all B tiles while A tiles are being transposed
    # cb_at: Mt tiles to hold all transposed A tiles for matmul phase
    # cb_out: double-buffered (2 tiles) for compute/writer overlap
    #
    # L1 budget check for worst case (Mt=64):
    # cb_a: 2 * 2KB = 4KB
    # cb_b: 64 * 2KB = 128KB
    # cb_at: 64 * 2KB = 128KB
    # cb_out: 2 * 2KB = 4KB
    # Total: ~264KB << 1.5MB L1 budget

    fmt_a = ttnn.CBFormatDescriptor(buffer_index=cb_a, data_format=ttnn.bfloat16, page_size=tile_size_bf16)
    fmt_b = ttnn.CBFormatDescriptor(buffer_index=cb_b, data_format=ttnn.bfloat16, page_size=tile_size_bf16)
    fmt_at = ttnn.CBFormatDescriptor(buffer_index=cb_at, data_format=ttnn.bfloat16, page_size=tile_size_bf16)
    fmt_out = ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=ttnn.bfloat16, page_size=tile_size_bf16)

    cb_a_desc = ttnn.CBDescriptor(total_size=2 * tile_size_bf16, core_ranges=all_cores, format_descriptors=[fmt_a])
    cb_b_desc = ttnn.CBDescriptor(total_size=Mt * tile_size_bf16, core_ranges=all_cores, format_descriptors=[fmt_b])
    cb_at_desc = ttnn.CBDescriptor(total_size=Mt * tile_size_bf16, core_ranges=all_cores, format_descriptors=[fmt_at])
    cb_out_desc = ttnn.CBDescriptor(total_size=2 * tile_size_bf16, core_ranges=all_cores, format_descriptors=[fmt_out])

    # TensorAccessorArgs - A in original layout, B, output
    a_acc = ttnn.TensorAccessorArgs(a)
    b_acc = ttnn.TensorAccessorArgs(b)
    out_acc = ttnn.TensorAccessorArgs(output)

    a_ct = list(a_acc.get_compile_time_args())
    b_ct = list(b_acc.get_compile_time_args())
    out_ct = list(out_acc.get_compile_time_args())

    a_rt = list(a_acc.get_common_runtime_args())
    b_rt = list(b_acc.get_common_runtime_args())
    out_rt = list(out_acc.get_common_runtime_args())

    # Reader compile-time args: [num_batches, Mt, Kt, Nt, cb_a, cb_b, total_out_tiles, ...accessor_args]
    reader_ct = [num_batches, Mt, Kt, Nt, cb_a, cb_b, total_out_tiles] + a_ct + b_ct

    # Compute compile-time args
    compute_ct = [num_batches, Mt, Kt, Nt, cb_a, cb_b, cb_out, cb_at,
                  total_out_tiles, base_tiles_per_core, extra, grid_x]

    # Writer compile-time args
    writer_ct = [total_out_tiles, cb_out] + out_ct

    # Reader kernel
    reader_k = ttnn.KernelDescriptor(
        kernel_source=reader_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=[[[]]],
        common_runtime_args=[a.buffer_address(), b.buffer_address(),
                             base_tiles_per_core, extra, grid_x, grid_y] + a_rt + b_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )

    # Compute kernel with fp32 dest accumulation for precision + HiFi2 math
    # HiFi2 gives good precision-speed tradeoff; LoFi was too imprecise for 96.6% pass rate
    compute_k = ttnn.KernelDescriptor(
        kernel_source=compute_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=[[[]]],
        common_runtime_args=[],
        config=ttnn.ComputeConfigDescriptor(
            fp32_dest_acc_en=True,
            math_fidelity=ttnn.MathFidelity.HiFi2,
        ),
    )

    # Writer kernel
    writer_k = ttnn.KernelDescriptor(
        kernel_source=writer_kernel_src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=[[[]]],
        common_runtime_args=[output.buffer_address(), base_tiles_per_core, extra, grid_x, grid_y] + out_rt,
        config=ttnn.WriterConfigDescriptor(),
    )

    program = ttnn.ProgramDescriptor(
        kernels=[reader_k, compute_k, writer_k],
        semaphores=[],
        cbs=[cb_a_desc, cb_b_desc, cb_at_desc, cb_out_desc],
    )

    return ttnn.generic_op([a, b, output], program)
