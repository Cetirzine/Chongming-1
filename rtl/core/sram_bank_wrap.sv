// ============================================================================
// Chongming-1 (CM1-DUV) — Double-Buffered SRAM Bank Wrapper w/ XOR Transpose
// Charter v0.1.0 | IEEE 1800-2017 | Synthesizable for ASAP7 7nm @ 1.5 GHz
//
// Features:
//   - Double-buffered 2 x 256x256b (16 KB) macro banks: simultaneous non-blocking
//     compute & DMA/fill access switched via buf_sel (0 stall cycles)
//   - Zero-cycle combinatorial bijective XOR row/col transpose address swizzle:
//       xpose=0: phys = {row, col ^ row}
//       xpose=1: phys = {col, row ^ col}
//     so reading (c, r) with xpose=1 fetches the exact word written at (r, c)
//     with xpose=0!
//   - `ifdef SYNTHESIS instantiates blackbox ASAP7 `fakeram7_256x256` macros
//     (exact pins: clk, ce_in, we_in, addr_in, wd_in, rd_out);
//     simulation uses clean behavioral 256x256 arrays.
// ============================================================================
module sram_bank_wrap
  import pkg_cm1_types::*;
(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         buf_sel,     // 0: Bank0=Compute, Bank1=DMA; 1: Bank1=Compute, Bank0=DMA

  // Compute port
  input  logic         comp_en,
  input  logic         comp_we,
  input  logic         comp_xpose,
  input  logic [7:0]   comp_addr,
  input  logic [255:0] comp_wdata,
  output logic [255:0] comp_rdata,
  output logic         comp_rvalid,

  // Shadow DMA / fill port
  input  logic         dma_en,
  input  logic         dma_we,
  input  logic         dma_xpose,
  input  logic [7:0]   dma_addr,
  input  logic [255:0] dma_wdata,
  output logic [255:0] dma_rdata,
  output logic         dma_rvalid
);

  // Zero-cycle combinatorial bijective XOR row/col transpose address swizzle
  function automatic logic [7:0] xor_swizzle(
    input logic [7:0] addr,
    input logic       xpose
  );
    logic [3:0] r, c;
    r = addr[7:4];
    c = addr[3:0];
    return xpose ? {c, r ^ c} : {r, c ^ r};
  endfunction

  logic [7:0]   comp_paddr, dma_paddr;
  logic         b0_ce, b0_we, b1_ce, b1_we;
  logic [7:0]   b0_addr, b1_addr;
  logic [255:0] b0_wd, b1_wd, b0_rd, b1_rd;

  assign comp_paddr = xor_swizzle(comp_addr, comp_xpose);
  assign dma_paddr  = xor_swizzle(dma_addr,  dma_xpose);

  // Double-buffer port muxing (combinatorial, 0-cycle switch)
  always_comb begin
    if (!buf_sel) begin
      b0_ce   = comp_en;
      b0_we   = comp_we;
      b0_addr = comp_paddr;
      b0_wd   = comp_wdata;

      b1_ce   = dma_en;
      b1_we   = dma_we;
      b1_addr = dma_paddr;
      b1_wd   = dma_wdata;
    end else begin
      b0_ce   = dma_en;
      b0_we   = dma_we;
      b0_addr = dma_paddr;
      b0_wd   = dma_wdata;

      b1_ce   = comp_en;
      b1_we   = comp_we;
      b1_addr = comp_paddr;
      b1_wd   = comp_wdata;
    end
  end

  // Track previous-cycle bank ownership so read data matches request-cycle buf_sel
  logic buf_sel_q;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      buf_sel_q   <= 1'b0;
      comp_rvalid <= 1'b0;
      dma_rvalid  <= 1'b0;
    end else begin
      buf_sel_q   <= buf_sel;
      comp_rvalid <= comp_en && !comp_we;
      dma_rvalid  <= dma_en  && !dma_we;
    end
  end

  assign comp_rdata = buf_sel_q ? b1_rd : b0_rd;
  assign dma_rdata  = buf_sel_q ? b0_rd : b1_rd;

`ifdef SYNTHESIS
  fakeram7_256x256 u_bank0 (
    .clk     (clk),
    .ce_in   (b0_ce),
    .we_in   (b0_we),
    .addr_in (b0_addr),
    .wd_in   (b0_wd),
    .rd_out  (b0_rd)
  );

  fakeram7_256x256 u_bank1 (
    .clk     (clk),
    .ce_in   (b1_ce),
    .we_in   (b1_we),
    .addr_in (b1_addr),
    .wd_in   (b1_wd),
    .rd_out  (b1_rd)
  );
`else
  logic [255:0] mem0 [0:255];
  logic [255:0] mem1 [0:255];
  logic [255:0] b0_rd_reg, b1_rd_reg;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      b0_rd_reg <= 256'd0;
    end else if (b0_ce) begin
      if (b0_we) mem0[b0_addr] <= b0_wd;
      b0_rd_reg <= mem0[b0_addr];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      b1_rd_reg <= 256'd0;
    end else if (b1_ce) begin
      if (b1_we) mem1[b1_addr] <= b1_wd;
      b1_rd_reg <= mem1[b1_addr];
    end
  end

  assign b0_rd = b0_rd_reg;
  assign b1_rd = b1_rd_reg;
`endif

endmodule : sram_bank_wrap
