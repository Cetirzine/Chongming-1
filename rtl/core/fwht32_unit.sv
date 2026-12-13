// ============================================================================
// Chongming-1 (CM1-DUV) — 5-Stage Pipelined Multiplier-Free FWHT-32 Butterfly
// Charter v0.1.0 | IEEE 1800-2017 | Synthesizable for ASAP7 7nm @ 1.5 GHz
//
// Computes y = H_32 (D_s x) using 160 signed 16-bit add/sub ops (0 multipliers),
// deterministic Rademacher sign mask sign_mask[31:0], optional per-stage /2
// scaling (shift_en=1 computes H_32(D_s x)/32), II=1, 5-cycle pipeline latency.
// ============================================================================
module fwht32_unit
  import pkg_cm1_types::*;
(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         valid_in,
  input  logic [511:0] x_in,       // 32 x signed 16-bit fixed-point lanes
  input  logic [31:0]  sign_mask,  // 1 = negate lane i before butterfly
  input  logic         shift_en,   // 0 = exact H_32(D_s x), 1 = arithmetic >>>1 per stage
  output logic         valid_out,
  output logic [511:0] y_out       // 32 x signed 16-bit fixed-point outputs
);

  // Pipeline registers for stages 0..4 (each holds 32 x signed 16-bit lanes)
  logic signed [15:0] stg [0:4][0:31];
  logic [4:0]         vld_pipe;
  logic [3:0]         sh_pipe;

  // Stage 0 combinational: Rademacher sign flip + Butterfly stride 1
  logic signed [15:0] c_s0 [0:31];
  logic signed [15:0] c_s1 [0:31];
  logic signed [15:0] c_s2 [0:31];
  logic signed [15:0] c_s3 [0:31];
  logic signed [15:0] c_s4 [0:31];

  always_comb begin
    logic signed [15:0] x_signed [0:31];
    logic signed [16:0] sum17, diff17;

    // Apply deterministic sign_mask
    for (int i = 0; i < 32; i = i + 1) begin
      logic signed [15:0] raw_v;
      raw_v       = $signed(x_in[16*i +: 16]);
      x_signed[i] = sign_mask[i] ? (-raw_v) : raw_v;
    end

    // Stage 0: stride = 1
    for (int base = 0; base < 32; base = base + 2) begin
      sum17        = {x_signed[base][15], x_signed[base]} + {x_signed[base+1][15], x_signed[base+1]};
      diff17       = {x_signed[base][15], x_signed[base]} - {x_signed[base+1][15], x_signed[base+1]};
      c_s0[base]   = shift_en ? sum17[16:1]  : sum17[15:0];
      c_s0[base+1] = shift_en ? diff17[16:1] : diff17[15:0];
    end

    // Stage 1: stride = 2
    for (int base = 0; base < 32; base = base + 4) begin
      for (int k = 0; k < 2; k = k + 1) begin
        sum17          = {stg[0][base+k][15], stg[0][base+k]} + {stg[0][base+k+2][15], stg[0][base+k+2]};
        diff17         = {stg[0][base+k][15], stg[0][base+k]} - {stg[0][base+k+2][15], stg[0][base+k+2]};
        c_s1[base+k]   = sh_pipe[0] ? sum17[16:1]  : sum17[15:0];
        c_s1[base+k+2] = sh_pipe[0] ? diff17[16:1] : diff17[15:0];
      end
    end

    // Stage 2: stride = 4
    for (int base = 0; base < 32; base = base + 8) begin
      for (int k = 0; k < 4; k = k + 1) begin
        sum17          = {stg[1][base+k][15], stg[1][base+k]} + {stg[1][base+k+4][15], stg[1][base+k+4]};
        diff17         = {stg[1][base+k][15], stg[1][base+k]} - {stg[1][base+k+4][15], stg[1][base+k+4]};
        c_s2[base+k]   = sh_pipe[1] ? sum17[16:1]  : sum17[15:0];
        c_s2[base+k+4] = sh_pipe[1] ? diff17[16:1] : diff17[15:0];
      end
    end

    // Stage 3: stride = 8
    for (int base = 0; base < 32; base = base + 16) begin
      for (int k = 0; k < 8; k = k + 1) begin
        sum17          = {stg[2][base+k][15], stg[2][base+k]} + {stg[2][base+k+8][15], stg[2][base+k+8]};
        diff17         = {stg[2][base+k][15], stg[2][base+k]} - {stg[2][base+k+8][15], stg[2][base+k+8]};
        c_s3[base+k]   = sh_pipe[2] ? sum17[16:1]  : sum17[15:0];
        c_s3[base+k+8] = sh_pipe[2] ? diff17[16:1] : diff17[15:0];
      end
    end

    // Stage 4: stride = 16
    for (int k = 0; k < 16; k = k + 1) begin
      sum17      = {stg[3][k][15], stg[3][k]} + {stg[3][k+16][15], stg[3][k+16]};
      diff17     = {stg[3][k][15], stg[3][k]} - {stg[3][k+16][15], stg[3][k+16]};
      c_s4[k]    = sh_pipe[3] ? sum17[16:1]  : sum17[15:0];
      c_s4[k+16] = sh_pipe[3] ? diff17[16:1] : diff17[15:0];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      vld_pipe <= 5'd0;
      sh_pipe  <= 4'd0;
      for (int s = 0; s < 5; s = s + 1) begin
        for (int i = 0; i < 32; i = i + 1) begin
          stg[s][i] <= 16'sd0;
        end
      end
    end else begin
      vld_pipe <= {vld_pipe[3:0], valid_in};
      sh_pipe  <= {sh_pipe[2:0], shift_en};
      for (int i = 0; i < 32; i = i + 1) begin
        stg[0][i] <= c_s0[i];
        stg[1][i] <= c_s1[i];
        stg[2][i] <= c_s2[i];
        stg[3][i] <= c_s3[i];
        stg[4][i] <= c_s4[i];
      end
    end
  end

  assign valid_out = vld_pipe[4];
  always_comb begin
    for (int i = 0; i < 32; i = i + 1) begin
      y_out[16*i +: 16] = stg[4][i];
    end
  end

endmodule : fwht32_unit
