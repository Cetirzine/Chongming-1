// ============================================================================
// Chongming-1 (CM1-DUV) Locked Shared SystemVerilog Types & Parameters
// Charter v0.1.0 — IEEE 1800-2017 compatible with Yosys+slang, Verilator 5, SBY
// ============================================================================
package pkg_cm1_types;
  /* verilator lint_off UNUSEDPARAM */

  // OCP Microscaling (MX) block length
  localparam int MX_BLOCK_K       = 32;
  localparam int CSA_WIDTH        = 36;  // 1 sign + 6 carry/int guard + 29 aligned mantissa
  localparam int CSA_FRAC_BITS    = 29;
  localparam int CSA_GUARD_BITS   = 6;

  // Compute precision modes for MX-BDPU
  typedef enum logic [2:0] {
    FMT_MXFP4_E2M1  = 3'd0,  // 4b: 1s 2e 1m (bias 1), 2.0x throughput
    FMT_MXFP6_E3M2  = 3'd1,  // 6b: 1s 3e 2m (bias 3), 1.0x throughput
    FMT_MXFP6_E2M3  = 3'd2,  // 6b: 1s 2e 3m (bias 1), 1.0x throughput
    FMT_MXFP8_E4M3  = 3'd3,  // 8b: 1s 4e 3m (bias 7), 1.0x throughput
    FMT_MXFP8_E5M2  = 3'd4,  // 8b: 1s 5e 2m (bias 15), 1.0x throughput
    FMT_W4A8        = 3'd5,  // Asymmetric weight E2M1 x act E4M3, 2.0x throughput
    FMT_BF16        = 3'd6,  // 16b: 1s 8e 7m (bias 127), 0.5x throughput
    FMT_RESERVED    = 3'd7
  } cm1_fmt_e;

  // BPD-GR Codec operating modes
  typedef enum logic [1:0] {
    CODEC_MODE_LOSSLESS    = 2'b00,  // Mode L: strictly lossless (D=0), +1b raw_bypass guarantee
    CODEC_MODE_PROG_Q1     = 2'b01,  // Mode P: drop 1 LSB mantissa bit-plane
    CODEC_MODE_PROG_Q2     = 2'b10,  // Mode P: drop 2 LSB mantissa bit-planes
    CODEC_MODE_SPARSE_24   = 2'b11   // 2:4 structured sparse nibble + 2b index packing
  } cm1_codec_mode_e;

  // TT-NoC / WaveColl canonical 64-bit router parameters (scales 4x -> 256-bit)
  localparam int NOC_PORTS        = 5;  // 0:Local, 1:North, 2:East, 3:South, 4:West
  localparam int NOC_PLANE_A_W    = 48; // Deterministic GCL wavefront plane (75%)
  localparam int NOC_PLANE_B_W    = 16; // Credit-based XY wormhole plane (25%)
  localparam int NOC_FLIT_W       = NOC_PLANE_A_W + NOC_PLANE_B_W; // 64b canonical
  localparam int NOC_GCL_DEPTH    = 64; // Cyclic time-triggered GCL depth
  localparam int NOC_PB_FIFO_D    = 4;  // Shallow credit FIFO depth for Plane B

  // Plane A inline AllReduce ALU ops
  typedef enum logic [1:0] {
    ICE_OP_PASS      = 2'b00,  // Direct crossbar forwarding
    ICE_OP_ADD_BF16  = 2'b01,  // Dual packed BF16 lane-wise saturating/RTNE add
    ICE_OP_ADD_FP32  = 2'b10,  // IEEE FP32 add on [31:0] + pass [47:32] metadata
    ICE_OP_ADD_INT32 = 2'b11   // Signed 32-bit exact fixed-point sum
  } cm1_ice_op_e;

  // Shift-2 Spare-Plane Remapper parameters (per 18->16 quadrant)
  localparam int SHIFT_N_LOGICAL  = 16;
  localparam int SHIFT_S_SPARE    = 2;
  localparam int SHIFT_N_PHYS     = SHIFT_N_LOGICAL + SHIFT_S_SPARE; // 18

  /* verilator lint_on UNUSEDPARAM */
endpackage : pkg_cm1_types
