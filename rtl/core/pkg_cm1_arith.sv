// ============================================================================
// Chongming-1 (CM1-DUV) — pkg_cm1_arith: explicit log-depth arithmetic helpers
// Charter v0.1.0 | Wave 2C timing closure | IEEE 1800-2017
//
// Why: Yosys maps `*`/multi-operand `+` through $macc/$fa into slow ASAP7 FAx1
// ripple structures that ABC cannot restructure, and plain `+` lowers to a
// ripple-leaning $alu.  These helpers expose explicit Kogge-Stone prefix
// carries, balanced LZC trees and a carry-save partial-product multiplier so
// ABC starts from a logarithmic-depth network.  All widths are padded to KW=40
// bits; callers zero-extend and slice, and constant-propagation prunes the
// unused upper prefix cells (bit i only depends on bits <= i).
// ============================================================================
// verilator lint_off UNUSEDSIGNAL
// (KW=40-bit padded arithmetic: upper bits are intentionally unused and pruned by synthesis)
package pkg_cm1_arith;

  localparam int KW = 40;

  // Kogge-Stone: c[i] = carry OUT of bit i (carry-in folded into bit 0)
  function automatic logic [KW-1:0] ks_carries(
    input logic [KW-1:0] a,
    input logic [KW-1:0] b,
    input logic          cin
  );
    logic [KW-1:0] g, p, gn, pn;
    g = a & b;
    p = a ^ b;
    g[0] = g[0] | (p[0] & cin);
    for (int d = 1; d < KW; d = d * 2) begin
      gn = g;
      pn = p;
      for (int i = d; i < KW; i = i + 1) begin
        gn[i] = g[i] | (p[i] & g[i-d]);
        pn[i] = p[i] & p[i-d];
      end
      g = gn;
      p = pn;
    end
    return g;
  endfunction

  // a + b + cin  (low bits of result valid for any narrower width)
  function automatic logic [KW-1:0] ks_sum(
    input logic [KW-1:0] a,
    input logic [KW-1:0] b,
    input logic          cin
  );
    logic [KW-1:0] c;
    c = ks_carries(a, b, cin);
    return (a ^ b) ^ {c[KW-2:0], cin};
  endfunction

  // a - b  (low bits valid for any narrower width)
  function automatic logic [KW-1:0] ks_sub(
    input logic [KW-1:0] a,
    input logic [KW-1:0] b
  );
    return ks_sum(a, ~b, 1'b1);
  endfunction

  // unsigned a >= b for w-bit operands (operands must already be < 2^w)
  function automatic logic ge_u8(input logic [7:0] a, input logic [7:0] b);
    logic [KW-1:0] c;
    c = ks_carries({32'd0, a}, {32'd0, ~b}, 1'b1);
    return c[7];
  endfunction

  function automatic logic ge_u9(input logic [8:0] a, input logic [8:0] b);
    logic [KW-1:0] c;
    c = ks_carries({31'd0, a}, {31'd0, ~b}, 1'b1);
    return c[8];
  endfunction

  function automatic logic ge_u32(input logic [31:0] a, input logic [31:0] b);
    logic [KW-1:0] c;
    c = ks_carries({8'd0, a}, {8'd0, ~b}, 1'b1);
    return c[31];
  endfunction

  // signed a >= b, 10-bit
  function automatic logic ge_s10(input logic [9:0] a, input logic [9:0] b);
    logic [KW-1:0] c;
    logic [9:0] ax, bx;
    ax = {~a[9], a[8:0]};
    bx = {~b[9], b[8:0]};
    c = ks_carries({30'd0, ax}, {30'd0, ~bx}, 1'b1);
    return c[9];
  endfunction

  // signed a >= b, 11-bit
  function automatic logic ge_s11(input logic [10:0] a, input logic [10:0] b);
    logic [KW-1:0] c;
    logic [10:0] ax, bx;
    ax = {~a[10], a[9:0]};
    bx = {~b[10], b[9:0]};
    c = ks_carries({29'd0, ax}, {29'd0, ~bx}, 1'b1);
    return c[10];
  endfunction

  // Balanced leading-zero count over a 64-bit word (MSB first).  Returns lz in
  // [0,63]; if the word is all-zero, az=1 and lz is don't-care.
  function automatic logic [5:0] lzc64(input logic [63:0] v, output logic az);
    logic [31:0] a1;  logic [31:0] c1;           // 1-bit counts
    logic [15:0] a2;  logic [15:0] [1:0] c2;
    logic [7:0]  a3;  logic [7:0]  [2:0] c3;
    logic [3:0]  a4;  logic [3:0]  [3:0] c4;
    logic [1:0]  a5;  logic [1:0]  [4:0] c5;
    logic        a6;  logic [5:0] c6;
    for (int j = 0; j < 32; j = j + 1) begin
      a1[j] = ~(v[2*j+1] | v[2*j]);
      c1[j] = ~v[2*j+1];                         // 0 if msb set else 1 (valid if !a1)
    end
    for (int j = 0; j < 16; j = j + 1) begin
      a2[j] = a1[2*j+1] & a1[2*j];
      c2[j] = a1[2*j+1] ? {1'b1, c1[2*j]} : {1'b0, c1[2*j+1]};
    end
    for (int j = 0; j < 8; j = j + 1) begin
      a3[j] = a2[2*j+1] & a2[2*j];
      c3[j] = a2[2*j+1] ? {1'b1, c2[2*j]} : {1'b0, c2[2*j+1]};
    end
    for (int j = 0; j < 4; j = j + 1) begin
      a4[j] = a3[2*j+1] & a3[2*j];
      c4[j] = a3[2*j+1] ? {1'b1, c3[2*j]} : {1'b0, c3[2*j+1]};
    end
    for (int j = 0; j < 2; j = j + 1) begin
      a5[j] = a4[2*j+1] & a4[2*j];
      c5[j] = a4[2*j+1] ? {1'b1, c4[2*j]} : {1'b0, c4[2*j+1]};
    end
    a6 = a5[1] & a5[0];
    c6 = a5[1] ? {1'b1, c5[0]} : {1'b0, c5[1]};
    az = a6;
    return c6;
  endfunction

  // 32-input population count (balanced adder tree of narrow 2-operand adds)
  function automatic logic [5:0] popcnt32(input logic [31:0] x);
    logic [15:0] [1:0] s1;
    logic [7:0]  [2:0] s2;
    logic [3:0]  [3:0] s3;
    logic [1:0]  [4:0] s4;
    for (int j = 0; j < 16; j = j + 1) s1[j] = {1'b0, x[2*j]} + {1'b0, x[2*j+1]};
    for (int j = 0; j < 8; j = j + 1)  s2[j] = {1'b0, s1[2*j]} + {1'b0, s1[2*j+1]};
    for (int j = 0; j < 4; j = j + 1)  s3[j] = {1'b0, s2[2*j]} + {1'b0, s2[2*j+1]};
    for (int j = 0; j < 2; j = j + 1)  s4[j] = {1'b0, s3[2*j]} + {1'b0, s3[2*j+1]};
    return {1'b0, s4[0]} + {1'b0, s4[1]};
  endfunction

  // 3:2 carry-save adder on 40-bit vectors (no FA cells: pure XOR/MAJ logic)
  function automatic void csa40(
    input  logic [KW-1:0] a,
    input  logic [KW-1:0] b,
    input  logic [KW-1:0] c,
    output logic [KW-1:0] s,
    output logic [KW-1:0] k
  );
    s = a ^ b ^ c;
    k = {((a[KW-2:0] & b[KW-2:0]) | (b[KW-2:0] & c[KW-2:0]) | (a[KW-2:0] & c[KW-2:0])), 1'b0};
  endfunction

  // 8x8 unsigned partial-product array reduced to carry-save form (2 x 16 bit)
  function automatic void mul8_csa(
    input  logic [7:0]  a,
    input  logic [7:0]  b,
    output logic [15:0] s_o,
    output logic [15:0] k_o
  );
    logic [KW-1:0] r [0:7];
    logic [KW-1:0] l1 [0:5];
    logic [KW-1:0] l2 [0:3];
    logic [KW-1:0] l3 [0:2];
    logic [KW-1:0] s_f, k_f;
    for (int i = 0; i < 8; i = i + 1)
      r[i] = KW'({8'd0, (a & {8{b[i]}})}) << i;
    csa40(r[0], r[1], r[2], l1[0], l1[1]);
    csa40(r[3], r[4], r[5], l1[2], l1[3]);
    l1[4] = r[6];
    l1[5] = r[7];
    csa40(l1[0], l1[1], l1[2], l2[0], l2[1]);
    csa40(l1[3], l1[4], l1[5], l2[2], l2[3]);
    csa40(l2[0], l2[1], l2[2], l3[0], l3[1]);
    l3[2] = l2[3];
    csa40(l3[0], l3[1], l3[2], s_f, k_f);
    s_o = s_f[15:0];
    k_o = k_f[15:0];
  endfunction

  // 4x4 unsigned partial-product array reduced to carry-save form (2 x 8 bit)
  function automatic void mul4_csa(
    input  logic [3:0] a,
    input  logic [3:0] b,
    output logic [7:0] s_o,
    output logic [7:0] k_o
  );
    logic [KW-1:0] r [0:3];
    logic [KW-1:0] l1 [0:2];
    logic [KW-1:0] s_f, k_f;
    for (int i = 0; i < 4; i = i + 1)
      r[i] = KW'({4'd0, (a & {4{b[i]}})}) << i;
    csa40(r[0], r[1], r[2], l1[0], l1[1]);
    l1[2] = r[3];
    csa40(l1[0], l1[1], l1[2], s_f, k_f);
    s_o = s_f[7:0];
    k_o = k_f[7:0];
  endfunction

endpackage : pkg_cm1_arith
