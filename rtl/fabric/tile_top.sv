// ============================================================================
// Chongming-1 (CM1-DUV) — Canonical Unified Tile Top-Level (tile_top.sv)
// Charter v0.1.0 | IEEE 1800-2017 | Synthesizable for ASAP7 7nm @ 1.5 GHz
//
// Integrates all 4 locked architectural pillars into one canonical tile slice:
//   - P1: shift2_remapper (N=16 <-> N+S=18 monotonic spare-plane remapper)
//   - P2: sram_bank_wrap (2 x fakeram7_256x256 w/ XOR transpose)
//         + fwht32_unit (5-stage multiplier-free H_32 butterfly)
//         + sr_philox (8-lane Xoroshiro64+ PRNG + E8M0 + RTNE/SR quantizer)
//         + mx_bdpu_lane (k=32 composable MXFP4/6/8/W4A8/BF16 + 36b CSA + FP32 acc)
//   - P3: bpd_gr_lane (64-bit full-duplex BPD-GR streaming boundary codec)
//   - P4: tt_noc_router (64-bit 5-port dual-plane GCL+ICE / XY DOR + mode_dynamic)
// ============================================================================
module tile_top
  import pkg_cm1_types::*;
(
  input  logic                                    clk,
  input  logic                                    rst_n,

  // --------------------------------------------------------------------------
  // Tile Datapath Inter-Pillar Steering Controls
  // --------------------------------------------------------------------------
  input  logic                                    bdpu_src_sr,          // 1: MX-BDPU A fed by sr_philox
  input  logic                                    bdpu_src_sram,        // 1: MX-BDPU B fed by SRAM comp port
  input  logic                                    noc_local_from_bdpu,  // 1: TT-NoC Plane A Local fed by BDPU FP32 acc
  input  logic                                    codec_src_dma,        // 1: BPD-GR enc fed by SRAM DMA read[63:0]
  input  logic                                    codec_loopback,       // 1: BPD-GR dec fed directly by enc output
  input  logic                                    dma_src_codec,        // 1: SRAM DMA write[63:0] fed by BPD-GR dec
  input  logic [15:0]                             noc_pa_meta_local,    // Upper 16b metadata attached to BDPU acc on Plane A

  // --------------------------------------------------------------------------
  // Pillar P1: Shift-2 Spare-Plane Remapper (16 logical <-> 18 physical, W=64)
  // --------------------------------------------------------------------------
  input  logic [SHIFT_N_PHYS-1:0]                 defect_mask,
  output logic                                    repair_ok,
  output logic [SHIFT_N_LOGICAL-1:0][1:0]         shift_sel,
  output logic [SHIFT_N_LOGICAL-1:0][4:0]         map_phys_idx,
  input  logic [SHIFT_N_LOGICAL-1:0]              s2_log_in_valid,
  input  logic [SHIFT_N_LOGICAL-1:0][63:0]        s2_log_in_data,
  output logic [SHIFT_N_PHYS-1:0]                 s2_phys_out_valid,
  output logic [SHIFT_N_PHYS-1:0][63:0]           s2_phys_out_data,
  input  logic [SHIFT_N_PHYS-1:0]                 s2_phys_in_valid,
  input  logic [SHIFT_N_PHYS-1:0][63:0]           s2_phys_in_data,
  output logic [SHIFT_N_LOGICAL-1:0]              s2_log_out_valid,
  output logic [SHIFT_N_LOGICAL-1:0][63:0]        s2_log_out_data,

  // --------------------------------------------------------------------------
  // Pillar P2a: Double-Buffered SRAM Bank Wrapper (2 x 256x256b + XOR swizzle)
  // --------------------------------------------------------------------------
  input  logic                                    sram_buf_sel,
  input  logic                                    sram_comp_en,
  input  logic                                    sram_comp_we,
  input  logic                                    sram_comp_xpose,
  input  logic [7:0]                              sram_comp_addr,
  input  logic [255:0]                            sram_comp_wdata,
  output logic [255:0]                            sram_comp_rdata,
  output logic                                    sram_comp_rvalid,

  input  logic                                    sram_dma_en,
  input  logic                                    sram_dma_we,
  input  logic                                    sram_dma_xpose,
  input  logic [7:0]                              sram_dma_addr,
  input  logic [255:0]                            sram_dma_wdata,
  output logic [255:0]                            sram_dma_rdata,
  output logic                                    sram_dma_rvalid,

  // --------------------------------------------------------------------------
  // Pillar P2b: Online FWHT-32 Butterfly Unit
  // --------------------------------------------------------------------------
  input  logic                                    fwht_valid_in,
  input  logic [511:0]                            fwht_x_in,
  input  logic [31:0]                             fwht_sign_mask,
  input  logic                                    fwht_shift_en,
  output logic                                    fwht_valid_out,
  output logic [511:0]                            fwht_y_out,

  // --------------------------------------------------------------------------
  // Pillar P2c: Philox/Xoroshiro64+ Stochastic Rounding & E8M0 Quantizer
  // --------------------------------------------------------------------------
  input  logic                                    sr_valid_in,
  input  logic [1023:0]                           sr_x_in,
  input  cm1_fmt_e                                sr_fmt,
  input  logic                                    sr_en,
  input  logic                                    sr_scale_override_en,
  input  logic [7:0]                              sr_scale_override,
  input  logic                                    sr_seed_load,
  input  logic [63:0]                             sr_seed_in,
  output logic                                    sr_valid_out,
  output logic [7:0]                              sr_scale_e8m0_out,
  output logic [255:0]                            sr_q_out,

  // --------------------------------------------------------------------------
  // Pillar P2d: Composable MX-BDPU Compute Lane (k=32, 36b CSA, FP32 master acc)
  // --------------------------------------------------------------------------
  input  logic                                    bdpu_valid_in,
  input  logic [255:0]                            bdpu_a_data,
  input  logic [255:0]                            bdpu_b_data,
  input  logic [7:0]                              bdpu_scale_a,
  input  logic [7:0]                              bdpu_scale_b,
  input  cm1_fmt_e                                bdpu_fmt,
  input  logic                                    bdpu_sp24_en,
  input  logic [31:0]                             bdpu_sp24_mask,
  input  logic                                    bdpu_acc_clear,
  input  logic                                    bdpu_acc_en,
  input  logic [2:0]                              bdpu_acc_slot,      // interleaved FP32 accumulator slot (0..4)
  output logic                                    bdpu_valid_out,
  output logic [31:0]                             bdpu_dot_out,
  output logic [31:0]                             bdpu_acc_out,       // value just written to slot bdpu_acc_slot_out
  output logic [2:0]                              bdpu_acc_slot_out,

  // --------------------------------------------------------------------------
  // Pillar P3: BPD-GR Line-Rate Boundary Codec (64b full-duplex, II=1)
  // --------------------------------------------------------------------------
  input  logic                                    codec_enc_in_valid,
  output logic                                    codec_enc_in_ready,
  input  cm1_codec_mode_e                         codec_enc_in_mode,
  input  logic                                    codec_enc_in_exp_reset,
  input  logic [7:0]                              codec_enc_in_exp,
  input  logic [63:0]                             codec_enc_in_data,

  output logic                                    codec_enc_out_valid,
  input  logic                                    codec_enc_out_ready,
  output cm1_codec_mode_e                         codec_enc_out_mode,
  output logic                                    codec_enc_out_exp_reset,
  output logic                                    codec_enc_out_raw_bypass,
  output logic [6:0]                              codec_enc_out_bitlen,
  output logic [6:0]                              codec_enc_out_payload_bitlen,
  output logic [72:0]                             codec_enc_out_packet,

  input  logic                                    codec_dec_in_valid,
  output logic                                    codec_dec_in_ready,
  input  cm1_codec_mode_e                         codec_dec_in_mode,
  input  logic                                    codec_dec_in_exp_reset,
  input  logic [72:0]                             codec_dec_in_packet,

  output logic                                    codec_dec_out_valid,
  input  logic                                    codec_dec_out_ready,
  output cm1_codec_mode_e                         codec_dec_out_mode,
  output logic [7:0]                              codec_dec_out_exp,
  output logic [63:0]                             codec_dec_out_data,

  // --------------------------------------------------------------------------
  // Pillar P4: TT-NoC / WaveColl 5-Port Dual-Plane Router + Inline ICE
  // --------------------------------------------------------------------------
  input  logic [3:0]                              noc_my_x,
  input  logic [3:0]                              noc_my_y,
  input  logic                                    noc_mode_dynamic,
  input  logic                                    noc_pa_run_en,
  input  logic                                    noc_slot_sync_rst,
  output logic [5:0]                              noc_slot_cnt_out,

  input  logic                                    noc_gcl_wr_en,
  input  logic [5:0]                              noc_gcl_wr_addr,
  input  logic [15:0]                             noc_gcl_wr_data,

  input  logic [NOC_PORTS-1:0]                    noc_pa_in_valid,
  input  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] noc_pa_in_data,
  output logic [NOC_PORTS-1:0]                    noc_pa_out_valid,
  output logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] noc_pa_out_data,

  input  logic [NOC_PORTS-1:0]                    noc_pb_in_valid,
  input  logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] noc_pb_in_flit,
  output logic [NOC_PORTS-1:0]                    noc_pb_credit_out,

  output logic [NOC_PORTS-1:0]                    noc_pb_out_valid,
  output logic [NOC_PORTS-1:0][NOC_PLANE_B_W-1:0] noc_pb_out_flit,
  input  logic [NOC_PORTS-1:0]                    noc_pb_credit_in
);

  // ==========================================================================
  // 1. Pillar P1: Shift-2 Spare-Plane Remapper (16 <-> 18, W=64)
  // ==========================================================================
  shift2_remapper #(
    .W (64)
  ) u_shift2 (
    .clk            (clk),
    .rst_n          (rst_n),
    .defect_mask    (defect_mask),
    .repair_ok      (repair_ok),
    .shift_sel      (shift_sel),
    .map_phys_idx   (map_phys_idx),
    .log_in_valid   (s2_log_in_valid),
    .log_in_data    (s2_log_in_data),
    .phys_out_valid (s2_phys_out_valid),
    .phys_out_data  (s2_phys_out_data),
    .phys_in_valid  (s2_phys_in_valid),
    .phys_in_data   (s2_phys_in_data),
    .log_out_valid  (s2_log_out_valid),
    .log_out_data   (s2_log_out_data)
  );

  // ==========================================================================
  // 2. Pillar P2a: Double-Buffered SRAM Bank Wrapper
  //    Optional DMA fill from BPD-GR decoded RX stream (dma_src_codec=1)
  // ==========================================================================
  logic [255:0] dma_wdata_mux;
  assign dma_wdata_mux = dma_src_codec
                         ? {sram_dma_wdata[255:64], codec_dec_out_data}
                         : sram_dma_wdata;

  sram_bank_wrap u_sram (
    .clk         (clk),
    .rst_n       (rst_n),
    .buf_sel     (sram_buf_sel),
    .comp_en     (sram_comp_en),
    .comp_we     (sram_comp_we),
    .comp_xpose  (sram_comp_xpose),
    .comp_addr   (sram_comp_addr),
    .comp_wdata  (sram_comp_wdata),
    .comp_rdata  (sram_comp_rdata),
    .comp_rvalid (sram_comp_rvalid),
    .dma_en      (sram_dma_en),
    .dma_we      (sram_dma_we),
    .dma_xpose   (sram_dma_xpose),
    .dma_addr    (sram_dma_addr),
    .dma_wdata   (dma_wdata_mux),
    .dma_rdata   (sram_dma_rdata),
    .dma_rvalid  (sram_dma_rvalid)
  );

  // ==========================================================================
  // 3. Pillar P2b: Online FWHT-32 Butterfly Unit
  // ==========================================================================
  fwht32_unit u_fwht (
    .clk       (clk),
    .rst_n     (rst_n),
    .valid_in  (fwht_valid_in),
    .x_in      (fwht_x_in),
    .sign_mask (fwht_sign_mask),
    .shift_en  (fwht_shift_en),
    .valid_out (fwht_valid_out),
    .y_out     (fwht_y_out)
  );

  // ==========================================================================
  // 4. Pillar P2c: Philox/Xoroshiro64+ SR + E8M0 Block Quantizer
  // ==========================================================================
  sr_philox u_sr (
    .clk               (clk),
    .rst_n             (rst_n),
    .valid_in          (sr_valid_in),
    .x_in              (sr_x_in),
    .fmt               (sr_fmt),
    .sr_en             (sr_en),
    .scale_override_en (sr_scale_override_en),
    .scale_override    (sr_scale_override),
    .seed_load         (sr_seed_load),
    .seed_in           (sr_seed_in),
    .valid_out         (sr_valid_out),
    .scale_e8m0_out    (sr_scale_e8m0_out),
    .q_out             (sr_q_out)
  );

  // ==========================================================================
  // 5. Pillar P2d: Composable MX-BDPU Lane (k=32, 36b CSA, FP32 Master Acc)
  //    Direct on-tile piping from sr_philox (operand A) & registered SRAM (operand B)
  //    (1-cycle SRAM read output register breaks fakeram7 clk-to-Q -> Stage-0 path)
  // ==========================================================================
  logic [255:0] sram_comp_rdata_q;
  logic [63:0]  sram_dma_rdata_lo_q;
  logic         sram_dma_rvalid_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      sram_comp_rdata_q   <= '0;
      sram_dma_rdata_lo_q <= '0;
      sram_dma_rvalid_q   <= 1'b0;
    end else begin
      sram_comp_rdata_q   <= sram_comp_rdata;
      sram_dma_rdata_lo_q <= sram_dma_rdata[63:0];
      sram_dma_rvalid_q   <= sram_dma_rvalid;
    end
  end

  logic         bdpu_v_mux;
  logic [255:0] bdpu_a_mux;
  logic [255:0] bdpu_b_mux;
  logic [7:0]   bdpu_sa_mux;

  assign bdpu_v_mux  = bdpu_src_sr   ? sr_valid_out      : bdpu_valid_in;
  assign bdpu_a_mux  = bdpu_src_sr   ? sr_q_out          : bdpu_a_data;
  assign bdpu_sa_mux = bdpu_src_sr   ? sr_scale_e8m0_out : bdpu_scale_a;
  assign bdpu_b_mux  = bdpu_src_sram ? sram_comp_rdata_q : bdpu_b_data;

  mx_bdpu_lane u_bdpu (
    .clk       (clk),
    .rst_n     (rst_n),
    .valid_in  (bdpu_v_mux),
    .a_data    (bdpu_a_mux),
    .b_data    (bdpu_b_mux),
    .scale_a   (bdpu_sa_mux),
    .scale_b   (bdpu_scale_b),
    .fmt       (bdpu_fmt),
    .sp24_en   (bdpu_sp24_en),
    .sp24_mask (bdpu_sp24_mask),
    .acc_clear (bdpu_acc_clear),
    .acc_en    (bdpu_acc_en),
    .acc_slot  (bdpu_acc_slot),
    .valid_out (bdpu_valid_out),
    .dot_out   (bdpu_dot_out),
    .acc_out   (bdpu_acc_out),
    .acc_slot_out (bdpu_acc_slot_out)
  );

  // ==========================================================================
  // 6. Pillar P3: BPD-GR Line-Rate Boundary Codec
  //    Optional TX feed from SRAM DMA read[63:0] & optional enc->dec loopback
  // ==========================================================================
  logic            enc_v_mux;
  logic [63:0]     enc_d_mux;
  logic            enc_out_rdy_mux;
  logic            dec_v_mux;
  cm1_codec_mode_e dec_m_mux;
  logic            dec_er_mux;
  logic [72:0]     dec_p_mux;

  assign enc_v_mux       = codec_src_dma  ? sram_dma_rvalid_q   : codec_enc_in_valid;
  assign enc_d_mux       = codec_src_dma  ? sram_dma_rdata_lo_q : codec_enc_in_data;
  assign enc_out_rdy_mux = codec_loopback ? codec_dec_in_ready  : codec_enc_out_ready;
  assign dec_v_mux       = codec_loopback ? codec_enc_out_valid : codec_dec_in_valid;
  assign dec_m_mux       = codec_loopback ? codec_enc_out_mode  : codec_dec_in_mode;
  assign dec_er_mux      = codec_loopback ? codec_enc_out_exp_reset : codec_dec_in_exp_reset;
  assign dec_p_mux       = codec_loopback ? codec_enc_out_packet    : codec_dec_in_packet;

  bpd_gr_lane u_codec (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .enc_in_valid           (enc_v_mux),
    .enc_in_ready           (codec_enc_in_ready),
    .enc_in_mode            (codec_enc_in_mode),
    .enc_in_exp_reset       (codec_enc_in_exp_reset),
    .enc_in_exp             (codec_enc_in_exp),
    .enc_in_data            (enc_d_mux),
    .enc_out_valid          (codec_enc_out_valid),
    .enc_out_ready          (enc_out_rdy_mux),
    .enc_out_mode           (codec_enc_out_mode),
    .enc_out_exp_reset      (codec_enc_out_exp_reset),
    .enc_out_raw_bypass     (codec_enc_out_raw_bypass),
    .enc_out_bitlen         (codec_enc_out_bitlen),
    .enc_out_payload_bitlen (codec_enc_out_payload_bitlen),
    .enc_out_packet         (codec_enc_out_packet),
    .dec_in_valid           (dec_v_mux),
    .dec_in_ready           (codec_dec_in_ready),
    .dec_in_mode            (dec_m_mux),
    .dec_in_exp_reset       (dec_er_mux),
    .dec_in_packet          (dec_p_mux),
    .dec_out_valid          (codec_dec_out_valid),
    .dec_out_ready          (codec_dec_out_ready),
    .dec_out_mode           (codec_dec_out_mode),
    .dec_out_exp            (codec_dec_out_exp),
    .dec_out_data           (codec_dec_out_data)
  );

  // ==========================================================================
  // 7. Pillar P4: TT-NoC / WaveColl 5-Port Dual-Plane Router + Inline ICE
  //    Local Plane A port 0 directly accepts BDPU FP32 accumulator for 1-cycle
  //    inline AllReduce with neighbor chiplets when noc_local_from_bdpu == 1!
  // ==========================================================================
  logic [NOC_PORTS-1:0]                    pa_v_mux;
  logic [NOC_PORTS-1:0][NOC_PLANE_A_W-1:0] pa_d_mux;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [NOC_PORTS-1:0][2:0]               noc_pb_cred_unused;
  logic [NOC_PORTS-1:0][2:0]               noc_pb_occ_unused;
  logic [NOC_PORTS-1:0][NOC_PORTS-1:0]     noc_pb_gnt_unused;
  logic [NOC_PORTS-1:0]                    noc_pb_turn_err_unused;
  /* verilator lint_on UNUSEDSIGNAL */

  always_comb begin
    pa_v_mux = noc_pa_in_valid;
    pa_d_mux = noc_pa_in_data;
    if (noc_local_from_bdpu) begin
      pa_v_mux[0] = bdpu_valid_out;
      pa_d_mux[0] = {noc_pa_meta_local, bdpu_acc_out};
    end
  end

  tt_noc_router u_noc (
    .clk               (clk),
    .rst_n             (rst_n),
    .my_x              (noc_my_x),
    .my_y              (noc_my_y),
    .mode_dynamic      (noc_mode_dynamic),
    .pa_run_en         (noc_pa_run_en),
    .slot_sync_rst     (noc_slot_sync_rst),
    .slot_cnt_out      (noc_slot_cnt_out),
    .gcl_wr_en         (noc_gcl_wr_en),
    .gcl_wr_addr       (noc_gcl_wr_addr),
    .gcl_wr_data       (noc_gcl_wr_data),
    .pa_in_valid       (pa_v_mux),
    .pa_in_data        (pa_d_mux),
    .pa_out_valid      (noc_pa_out_valid),
    .pa_out_data       (noc_pa_out_data),
    .pb_in_valid       (noc_pb_in_valid),
    .pb_in_flit        (noc_pb_in_flit),
    .pb_credit_out     (noc_pb_credit_out),
    .pb_out_valid      (noc_pb_out_valid),
    .pb_out_flit       (noc_pb_out_flit),
    .pb_credit_in      (noc_pb_credit_in),
    .pb_cred_cnt_dbg   (noc_pb_cred_unused),
    .pb_occ_dbg        (noc_pb_occ_unused),
    .pb_gnt_matrix_dbg (noc_pb_gnt_unused),
    .pb_turn_err_dbg   (noc_pb_turn_err_unused)
  );

endmodule : tile_top
