// ============================================================================
// Formal Verification Harness: bpd_gr_lossless_fv.sv
// Proves for ALL 64-bit inputs & 8-bit exponents in CODEC_MODE_LOSSLESS:
//   1. Exact 3-cycle encode & 3-cycle decode (6-cycle total) latency
//   2. Bit-exact round-trip: dec_out_data == d6_data && dec_out_exp == d6_exp
//      (including incompressible high-entropy data triggering raw_bypass=1!)
//   3. Strict worst-case length ceiling:
//      enc_out_bitlen <= 73 (64b + 8b + 1b) & enc_out_payload_bitlen <= 65 (64b + 1b)
//   4. Zero stall / zero drop under arbitrary valid/bubble streaming sequences
// ============================================================================
module bpd_gr_lossless_fv
  import pkg_cm1_types::*;
(
  input  logic        clk,
  input  logic        rst_n,
  input  logic        in_valid,
  input  logic        in_exp_reset,
  input  logic [7:0]  in_exp,
  input  logic [63:0] in_data
);

  logic            enc_in_ready;
  logic            enc_out_valid;
  cm1_codec_mode_e enc_out_mode;
  logic            enc_out_exp_reset;
  logic            enc_out_raw_bypass;
  logic [6:0]      enc_out_bitlen;
  logic [6:0]      enc_out_payload_bitlen;
  logic [72:0]     enc_out_packet;

  logic            dec_in_ready;
  logic            dec_out_valid;
  cm1_codec_mode_e dec_out_mode;
  logic [7:0]      dec_out_exp;
  logic [63:0]     dec_out_data;

  bpd_gr_lane u_dut (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .enc_in_valid           (in_valid),
    .enc_in_ready           (enc_in_ready),
    .enc_in_mode            (CODEC_MODE_LOSSLESS),
    .enc_in_exp_reset       (in_exp_reset),
    .enc_in_exp             (in_exp),
    .enc_in_data            (in_data),
    .enc_out_valid          (enc_out_valid),
    .enc_out_ready          (dec_in_ready),
    .enc_out_mode           (enc_out_mode),
    .enc_out_exp_reset      (enc_out_exp_reset),
    .enc_out_raw_bypass     (enc_out_raw_bypass),
    .enc_out_bitlen         (enc_out_bitlen),
    .enc_out_payload_bitlen (enc_out_payload_bitlen),
    .enc_out_packet         (enc_out_packet),
    .dec_in_valid           (enc_out_valid),
    .dec_in_ready           (dec_in_ready),
    .dec_in_mode            (enc_out_mode),
    .dec_in_exp_reset       (enc_out_exp_reset),
    .dec_in_packet          (enc_out_packet),
    .dec_out_valid          (dec_out_valid),
    .dec_out_ready          (1'b1),
    .dec_out_mode           (dec_out_mode),
    .dec_out_exp            (dec_out_exp),
    .dec_out_data           (dec_out_data)
  );

  // Reference 6-cycle shift register tracking every accepted beat
  logic        v_sr   [0:5];
  logic [7:0]  exp_sr [0:5];
  logic [63:0] dat_sr [0:5];

  logic f_init = 1'b1;
  always_ff @(posedge clk) f_init <= 1'b0;
  always_comb if (f_init) assume (!rst_n);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int k = 0; k < 6; k++) begin
        v_sr[k]   <= 1'b0;
        exp_sr[k] <= 8'd0;
        dat_sr[k] <= 64'd0;
      end
    end else begin
      v_sr[0]   <= in_valid;
      exp_sr[0] <= in_exp;
      dat_sr[0] <= in_data;
      for (int k = 1; k < 6; k++) begin
        v_sr[k]   <= v_sr[k - 1];
        exp_sr[k] <= exp_sr[k - 1];
        dat_sr[k] <= dat_sr[k - 1];
      end
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n) begin
      // Zero stall with out_ready=1 (II=1)
      assert (enc_in_ready == 1'b1);
      assert (dec_in_ready == 1'b1);

      // Exact 3-cycle encoder latency + strict +1b worst-case length bounds
      assert (enc_out_valid == v_sr[2]);
      if (enc_out_valid) begin
        assert (enc_out_mode == CODEC_MODE_LOSSLESS);
        assert (enc_out_bitlen <= 7'd73);
        assert (enc_out_payload_bitlen <= 7'd65);
        assert (enc_out_bitlen >= 7'd11);
        if (enc_out_raw_bypass) begin
          assert (enc_out_packet[72] == 1'b1);
          assert (enc_out_bitlen == 7'd73);
          assert (enc_out_payload_bitlen == 7'd65);
        end else begin
          assert (enc_out_packet[72] == 1'b0);
        end
      end

      // Exact 6-cycle round-trip lossless bijection: decode(encode(x)) == x
      assert (dec_out_valid == v_sr[5]);
      if (dec_out_valid) begin
        assert (dec_out_mode == CODEC_MODE_LOSSLESS);
        assert (dec_out_exp == exp_sr[5]);
        assert (dec_out_data == dat_sr[5]);
      end
    end
  end

endmodule : bpd_gr_lossless_fv
