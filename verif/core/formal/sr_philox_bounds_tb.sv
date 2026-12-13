// Formal verification harness for sr_philox:
//   1. RTNE Monotonicity: for finite FP32 x1 <= x2 (same fmt & E8M0 scale),
//        rtne(x1) <= rtne(x2)
//   2. SR Grid-Bracket Property: for any finite FP32 x and any PRNG state,
//        floor_grid(x) <= sr(x) <= ceil_grid(x), exact points are invariant,
//        and |mag(sr(x)) - mag(rtne(x))| <= 1
//   3. Finite-Input Safety: never produces illegal NaN/Inf on finite inputs
module sr_philox_bounds_tb
  import pkg_cm1_types::*;
(
  input  logic        clk,
  input  logic        valid_in,
  input  logic [31:0] x1_fp32,
  input  logic [31:0] x2_fp32,
  input  cm1_fmt_e    fmt,
  input  logic [7:0]  scale_ovr,
  input  logic [63:0] seed_in
);

  logic [3:0] cyc = 4'd0;
  logic       rst_n, seed_load;
  always_ff @(posedge clk) begin
    if (cyc < 4'd15) cyc <= cyc + 4'd1;
  end
  assign rst_n     = (cyc >= 4'd2);
  assign seed_load = (cyc == 4'd2);

  // Helper: IEEE-754 finite float32 total ordering (x1 <= x2, treating -0 == +0)
  function automatic logic fp32_le(input logic [31:0] a, input logic [31:0] b);
    logic az, bz;
    az = (a[30:0] == 31'd0);
    bz = (b[30:0] == 31'd0);
    if (az && bz) return 1'b1;
    if (a[31] && !b[31]) return 1'b1;
    if (!a[31] && b[31]) return 1'b0;
    if (!a[31]) return (a[30:0] <= b[30:0]);
    else        return (a[30:0] >= b[30:0]);
  endfunction

  // Helper: signed magnitude order of encoded OCP MX element (q1 <= q2)
  function automatic logic mx_le(
    input logic [7:0] q1,
    input logic [7:0] q2,
    input cm1_fmt_e   f
  );
    logic       s1, s2;
    logic [6:0] m1, m2;
    unique case (f)
      FMT_MXFP4_E2M1: begin s1 = q1[3]; m1 = {4'd0, q1[2:0]}; s2 = q2[3]; m2 = {4'd0, q2[2:0]}; end
      FMT_MXFP6_E3M2,
      FMT_MXFP6_E2M3: begin s1 = q1[5]; m1 = {2'd0, q1[4:0]}; s2 = q2[5]; m2 = {2'd0, q2[4:0]}; end
      default:        begin s1 = q1[7]; m1 = q1[6:0];         s2 = q2[7]; m2 = q2[6:0];         end
    endcase
    if (m1 == 7'd0 && m2 == 7'd0) return 1'b1;
    if (s1 && !s2) return 1'b1;
    if (!s1 && s2) return 1'b0;
    if (!s1) return (m1 <= m2);
    else     return (m1 >= m2);
  endfunction

  function automatic logic [6:0] mx_mag(input logic [7:0] q, input cm1_fmt_e f);
    unique case (f)
      FMT_MXFP4_E2M1: return {4'd0, q[2:0]};
      FMT_MXFP6_E3M2,
      FMT_MXFP6_E2M3: return {2'd0, q[4:0]};
      default:        return q[6:0];
    endcase
  endfunction

  function automatic logic mx_sign(input logic [7:0] q, input cm1_fmt_e f);
    unique case (f)
      FMT_MXFP4_E2M1: return q[3];
      FMT_MXFP6_E3M2,
      FMT_MXFP6_E2M3: return q[5];
      default:        return q[7];
    endcase
  endfunction

  function automatic logic [6:0] mx_max_mag(input cm1_fmt_e f);
    unique case (f)
      FMT_MXFP4_E2M1: return 7'h07;
      FMT_MXFP6_E3M2: return 7'h1F;
      FMT_MXFP6_E2M3: return 7'h1F;
      FMT_MXFP8_E4M3: return 7'h7E;
      default:        return 7'h7B;
    endcase
  endfunction

  // Constrain inputs to valid MX formats (0..4) and finite FP32 values with x1 <= x2;
  // drive one fully unconstrained symbolic transaction at cyc==3 after arbitrary seed_load at cyc==2.
  always_comb begin
    assume (fmt <= FMT_MXFP8_E5M2);
    assume (x1_fp32[30:23] != 8'hFF);
    assume (x2_fp32[30:23] != 8'hFF);
    assume (fp32_le(x1_fp32, x2_fp32));
    if (cyc == 4'd3) begin
      assume (valid_in == 1'b1);
    end else begin
      assume (valid_in == 1'b0);
      assume (x1_fp32 == 32'd0);
      assume (x2_fp32 == 32'd0);
    end
  end

  // Pack x1 in lane 0, x2 in lane 1 (other lanes zero) to check both on ONE RTNE
  // instance AND compare lane 0 on an SR instance in lockstep!
  logic [1023:0] x_bus;
  assign x_bus = {960'd0, x2_fp32, x1_fp32};

  logic         vld_rtne, vld_sr;
  logic [7:0]   s_rtne, s_sr;
  logic [255:0] q_rtne, q_sr;

  sr_philox u_rtne (
    .clk               (clk),
    .rst_n             (rst_n),
    .valid_in          (valid_in && !seed_load),
    .x_in              (x_bus),
    .fmt               (fmt),
    .sr_en             (1'b0),
    .scale_override_en (1'b1),
    .scale_override    (scale_ovr),
    .seed_load         (seed_load),
    .seed_in           (seed_in),
    .valid_out         (vld_rtne),
    .scale_e8m0_out    (s_rtne),
    .q_out             (q_rtne)
  );

  sr_philox u_sr (
    .clk               (clk),
    .rst_n             (rst_n),
    .valid_in          (valid_in && !seed_load),
    .x_in              (x_bus),
    .fmt               (fmt),
    .sr_en             (1'b1),
    .scale_override_en (1'b1),
    .scale_override    (scale_ovr),
    .seed_load         (seed_load),
    .seed_in           (seed_in),
    .valid_out         (vld_sr),
    .scale_e8m0_out    (s_sr),
    .q_out             (q_sr)
  );

  // Track fmt and sign of x1 across 3-cycle pipeline latency
  cm1_fmt_e fmt_d [0:2];
  logic     sgn1_d [0:2];
  logic     bypass_d;
  logic [6:0] floor_d;
  logic     exact_d;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int d = 0; d < 3; d = d + 1) begin
        fmt_d[d]  <= FMT_MXFP4_E2M1;
        sgn1_d[d] <= 1'b0;
      end
      bypass_d <= 1'b0;
      floor_d  <= 7'd0;
      exact_d  <= 1'b0;
    end else begin
      fmt_d[0]  <= fmt;
      fmt_d[1]  <= fmt_d[0];
      fmt_d[2]  <= fmt_d[1];
      sgn1_d[0] <= x1_fp32[31];
      sgn1_d[1] <= sgn1_d[0];
      sgn1_d[2] <= sgn1_d[1];
      // Tap Stage-2 internal grid coordinates of lane 0 right before Stage-3 register
      bypass_d  <= u_sr.bypass_s2[0];
      floor_d   <= u_sr.floor_code_s2[0];
      exact_d   <= (u_sr.frac8_s2[0] == 8'd0) && (!u_sr.sticky_s2[0]);
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n) begin
      assert (vld_rtne == vld_sr);
      if (vld_rtne) begin
        logic [7:0] q_r1, q_r2, q_s1;
        logic [6:0] m_r1, m_s1, max_m, ceil_m;
        q_r1  = q_rtne[7:0];
        q_r2  = q_rtne[15:8];
        q_s1  = q_sr[7:0];
        m_r1  = mx_mag(q_r1, fmt_d[2]);
        m_s1  = mx_mag(q_s1, fmt_d[2]);
        max_m = mx_max_mag(fmt_d[2]);

        // Property 1: RTNE Monotonicity (x1 <= x2 -> rtne(x1) <= rtne(x2))
        assert (mx_le(q_r1, q_r2, fmt_d[2]));

        // Property 2: Finite-Input Safety (no NaN/Inf, sign preserved)
        assert (m_r1 <= max_m);
        assert (m_s1 <= max_m);
        assert (mx_sign(q_r1, fmt_d[2]) == sgn1_d[2]);
        assert (mx_sign(q_s1, fmt_d[2]) == sgn1_d[2]);

        // Property 3: Exact SR Grid-Bracket (floor_grid(x) <= sr(x) <= ceil_grid(x))
        if (!bypass_d) begin
          ceil_m = (exact_d || (floor_d >= max_m)) ? ((floor_d > max_m) ? max_m : floor_d)
                                                   : (floor_d + 7'd1);
          assert (m_s1 >= ((floor_d > max_m) ? max_m : floor_d));
          assert (m_s1 <= ceil_m);
          if (exact_d) begin
            assert (m_s1 == m_r1);
          end
        end else begin
          assert (q_s1 == q_r1);
        end

        // Property 4: SR vs RTNE distance <= 1 grid step
        assert ((m_s1 <= m_r1 + 7'd1) && (m_r1 <= m_s1 + 7'd1));
      end
    end
  end

endmodule : sr_philox_bounds_tb
