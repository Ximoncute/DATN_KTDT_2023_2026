module npu_ppu #(
  parameter int N = 16,
  parameter int LANES = 8,
  parameter int ACC_AW = 9,
  parameter int A_AW = 12,
  parameter int P_AW = 7,
  parameter int O_AW = 9
) (
  input  logic                clk,
  input  logic                rst,

  input  logic                fin_req,
  input  logic                fin_acc_bank,
  input  logic                fin_o_bank,
  input  logic [O_AW-1:0]     fin_o_line,
  input  logic [ACC_AW:0]     fin_pixels,
  input  logic [7:0]          fin_out_zp,
  input  logic [7:0]          fin_act_min,
  input  logic [7:0]          fin_act_max,
  input  logic                fin_use_lut,
  input  logic                fin_p_bank,
  input  logic [P_AW-1:0]     fin_p_line,
  output logic                fin_ack,

  input  logic                elt_req,
  input  logic [511:0]        elt_ins,
  output logic                elt_ack,

  output logic                busy,

  output logic                p_rd_en,
  output logic                p_rd_bank,
  output logic [P_AW-1:0]     p_rd_addr,
  input  logic [127:0]        p_rd_data,

  output logic                acc_rd_en,
  output logic                acc_rd_bank,
  output logic [ACC_AW-1:0]   acc_rd_addr,
  input  logic [N*32-1:0]     acc_rd_data,
  output logic                acc_wr_en,
  output logic                acc_wr_bank,
  output logic [ACC_AW-1:0]   acc_wr_addr,
  output logic [N*32-1:0]     acc_wr_data,

  output logic                a_rd_en,
  output logic                a_rd_bank,
  output logic [A_AW-1:0]     a_rd_addr,
  input  logic [127:0]        a_rd_data,

  output logic                o_wr_en,
  output logic                o_wr_bank,
  output logic [O_AW-1:0]     o_wr_addr,
  output logic [127:0]        o_wr_data,

  input  logic                lut_wr_en,
  input  logic [3:0]          lut_wr_line,
  input  logic [127:0]        lut_wr_data
);
  import npu_isa_pkg::*;

  localparam int LAT = 10;
  localparam logic [1:0] PASS_FINAL = 2'd0;
  localparam logic [1:0] PASS_ELT1 = 2'd1;
  localparam logic [1:0] PASS_ELT2 = 2'd2;
  localparam logic [1:0] PASS_ELT3 = 2'd3;

  typedef enum logic [2:0] {S_IDLE, S_LATCH, S_RUN, S_DRAIN} state_t;
  state_t state;

  logic [7:0] lut [256];
  logic [127:0] params [12];
  logic [3:0] latch_cnt;
  logic latch_rd_v;
  logic [3:0] latch_rd_idx;

  logic is_elt;
  logic [1:0] pass;
  logic acc_bank_r, o_bank_r, use_lut_r;
  logic [O_AW-1:0] o_line_r;
  logic [ACC_AW:0] pixels_r;
  logic signed [31:0] out_zp_r, act_min_r, act_max_r;
  logic [A_AW-1:0] elt_line1, elt_line2;
  logic elt_bank1, elt_bank2;
  logic signed [31:0] elt_off1, elt_off2, elt_m1, elt_m2, elt_mo;
  logic signed [7:0] elt_s1, elt_s2, elt_so;
  logic [4:0] elt_ls;

  logic [ACC_AW:0] iss_pix;
  logic iss_half;
  logic iss_done;
  logic [4:0] drain_cnt;
  logic p_bank_r;
  logic [P_AW-1:0] p_line_r;
  logic [31:0] acc_lane [LANES];
  logic [7:0] act_lane [LANES];
  logic signed [31:0] clamp_q [LANES];
  logic [31:0] elt_v [LANES];
  logic [31:0] e_acc_bank, e_o_bank, e_o_off, e_pixels, e_zp, e_min, e_max, e_flags, e_b1, e_b2, e_off1, e_off2, e_s1, e_s2, e_so, e_ls;

  logic d_valid;
  logic [ACC_AW-1:0] d_pix;
  logic d_half;

  logic ctl_v [LAT];
  logic [ACC_AW-1:0] ctl_pix [LAT];
  logic ctl_half [LAT];

  logic lane_out_v [LANES];
  logic signed [31:0] lane_out [LANES];
  logic signed [31:0] lane_src [LANES];
  logic signed [31:0] lane_bias [LANES];
  logic signed [31:0] lane_mult [LANES];
  logic signed [7:0] lane_shift [LANES];
  logic [4:0] lane_pre;

  logic [N*32-1:0] src_row;
  logic [127:0] src_line;

  logic o1_v, o1_half;
  logic q0_v, q0_half;
  logic [ACC_AW-1:0] q0_pix;
  logic signed [31:0] q0_val [LANES];
  logic [A_AW-1:0] iss_aline;
  logic [ACC_AW-1:0] o1_pix;
  logic [7:0] o1_byte [LANES];
  logic o2_v, o2_half;
  logic [ACC_AW-1:0] o2_pix;
  logic [7:0] o2_byte [LANES];
  logic [LANES*8-1:0] o_low;
  logic [LANES*32-1:0] acc_low;

  wire issuing = (state == S_RUN) && !iss_done;
  wire src_is_acc = (pass == PASS_FINAL) || (pass == PASS_ELT3);

  logic lut_we_q;
  logic [3:0] lut_line_q;
  logic [127:0] lut_data_q;
  always_ff @(posedge clk) begin
    lut_we_q <= lut_wr_en;
    lut_line_q <= lut_wr_line;
    lut_data_q <= lut_wr_data;
    if (lut_we_q) begin
      for (int i = 0; i < 16; i++) lut[{lut_line_q, 4'(i)}] <= lut_data_q[i*8 +: 8];
    end
  end

  always_comb begin
    p_rd_en = (state == S_LATCH) && (latch_cnt < 4'd12);
    p_rd_bank = p_bank_r;
    p_rd_addr = p_line_r + P_AW'(latch_cnt);
    a_rd_en = 1'b0;
    a_rd_bank = 1'b0;
    a_rd_addr = '0;
    acc_rd_en = 1'b0;
    acc_rd_bank = acc_bank_r;
    acc_rd_addr = '0;
    if (issuing && !iss_half) begin
      if (src_is_acc) begin
        acc_rd_en = 1'b1;
        acc_rd_addr = iss_pix[ACC_AW-1:0];
      end else begin
        a_rd_en = 1'b1;
        a_rd_bank = (pass == PASS_ELT1) ? elt_bank1 : elt_bank2;
        a_rd_addr = iss_aline;
      end
    end
    if ((pass == PASS_ELT2) && ctl_v[LAT-2] && !ctl_half[LAT-2]) begin
      acc_rd_en = 1'b1;
      acc_rd_addr = ctl_pix[LAT-2];
    end
  end

  always_comb begin
    src_row = acc_rd_data;
    src_line = a_rd_data;
    lane_pre = (pass == PASS_ELT1 || pass == PASS_ELT2) ? elt_ls : 5'd0;
    for (int l = 0; l < LANES; l++) begin
      acc_lane[l] = d_half ? src_row[(LANES + l)*32 +: 32] : src_row[l*32 +: 32];
      act_lane[l] = d_half ? src_line[(LANES + l)*8 +: 8] : src_line[l*8 +: 8];
      lane_src[l] = src_is_acc ? $signed(acc_lane[l]) : {{24{act_lane[l][7]}}, act_lane[l]};
      case (pass)
        PASS_FINAL: begin
          lane_bias[l] = $signed(params[(d_half ? 2 : 0) + l / 4][(l % 4)*32 +: 32]);
          lane_mult[l] = $signed(params[4 + (d_half ? 2 : 0) + l / 4][(l % 4)*32 +: 32]);
          lane_shift[l] = $signed(params[8 + (d_half ? 2 : 0) + l / 4][(l % 4)*32 +: 8]);
        end
        PASS_ELT1: begin
          lane_bias[l] = elt_off1;
          lane_mult[l] = elt_m1;
          lane_shift[l] = elt_s1;
        end
        PASS_ELT2: begin
          lane_bias[l] = elt_off2;
          lane_mult[l] = elt_m2;
          lane_shift[l] = elt_s2;
        end
        default: begin
          lane_bias[l] = 32'sd0;
          lane_mult[l] = elt_mo;
          lane_shift[l] = elt_so;
        end
      endcase
    end
  end

  genvar gl;
  generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane
      npu_ppu_lane u_lane (
        .clk(clk), .in_valid(d_valid), .in_src(lane_src[gl]), .in_bias(lane_bias[gl]), .in_preshift(lane_pre),
        .in_mult(lane_mult[gl]), .in_shift(lane_shift[gl]), .out_valid(lane_out_v[gl]), .out_val(lane_out[gl]));
    end
  endgenerate

  always_ff @(posedge clk) begin
    ctl_v[0] <= d_valid;
    ctl_pix[0] <= d_pix;
    ctl_half[0] <= d_half;
    for (int s = 1; s < LAT; s++) begin
      ctl_v[s] <= ctl_v[s-1];
      ctl_pix[s] <= ctl_pix[s-1];
      ctl_half[s] <= ctl_half[s-1];
    end
  end

  always_comb begin
    for (int l = 0; l < LANES; l++) begin
      clamp_q[l] = lane_out[l] + out_zp_r;
      elt_v[l] = lane_out[l];
      if (pass == PASS_ELT2) elt_v[l] = lane_out[l] + (ctl_half[LAT-1] ? acc_rd_data[(LANES + l)*32 +: 32] : acc_rd_data[l*32 +: 32]);
    end
  end

  always_ff @(posedge clk) begin
    q0_v <= ctl_v[LAT-1] && (pass != PASS_ELT1) && (pass != PASS_ELT2);
    q0_half <= ctl_half[LAT-1];
    q0_pix <= ctl_pix[LAT-1];
    for (int l = 0; l < LANES; l++) q0_val[l] <= clamp_q[l];
    o1_v <= q0_v;
    o1_half <= q0_half;
    o1_pix <= q0_pix;
    for (int l = 0; l < LANES; l++) begin
      if (q0_val[l] < act_min_r) o1_byte[l] <= act_min_r[7:0];
      else if (q0_val[l] > act_max_r) o1_byte[l] <= act_max_r[7:0];
      else o1_byte[l] <= q0_val[l][7:0];
    end
    o2_v <= o1_v;
    o2_half <= o1_half;
    o2_pix <= o1_pix;
    for (int l = 0; l < LANES; l++) o2_byte[l] <= use_lut_r ? lut[o1_byte[l] ^ 8'h80] : o1_byte[l];
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      o_wr_en <= 1'b0;
      acc_wr_en <= 1'b0;
    end else begin
      o_wr_en <= o2_v && o2_half;
      acc_wr_en <= ctl_v[LAT-1] && ctl_half[LAT-1] && (pass == PASS_ELT1 || pass == PASS_ELT2);
    end
    if (o2_v) begin
      if (!o2_half) begin
        for (int l = 0; l < LANES; l++) o_low[l*8 +: 8] <= o2_byte[l];
      end else begin
        o_wr_addr <= o_line_r + O_AW'(o2_pix);
        for (int l = 0; l < LANES; l++) o_wr_data[(LANES + l)*8 +: 8] <= o2_byte[l];
        o_wr_data[LANES*8-1:0] <= o_low;
      end
    end
    if (ctl_v[LAT-1] && (pass == PASS_ELT1 || pass == PASS_ELT2)) begin
      for (int l = 0; l < LANES; l++) begin
        if (!ctl_half[LAT-1]) acc_low[l*32 +: 32] <= elt_v[l];
        else acc_wr_data[(LANES + l)*32 +: 32] <= elt_v[l];
      end
      if (ctl_half[LAT-1]) begin
        acc_wr_addr <= ctl_pix[LAT-1];
        acc_wr_data[LANES*32-1:0] <= acc_low;
      end
    end
  end

  assign o_wr_bank = o_bank_r;
  assign acc_wr_bank = acc_bank_r;
  assign busy = state != S_IDLE;

  always_ff @(posedge clk) begin
    latch_rd_v <= p_rd_en;
    latch_rd_idx <= latch_cnt;
    if (latch_rd_v) params[latch_rd_idx] <= p_rd_data;
  end

  assign e_acc_bank = ELT_ACC_BANK(elt_ins);
  assign e_o_bank = ELT_O_BANK(elt_ins);
  assign e_o_off = ELT_O_OFF(elt_ins);
  assign e_pixels = ELT_PIXELS(elt_ins);
  assign e_zp = ELT_OUT_ZP(elt_ins);
  assign e_min = ELT_ACT_MIN(elt_ins);
  assign e_max = ELT_ACT_MAX(elt_ins);
  assign e_flags = COMMON_FLAGS(elt_ins);
  assign e_b1 = ELT_A_BANK1(elt_ins);
  assign e_b2 = ELT_A_BANK2(elt_ins);
  assign e_off1 = ELT_A_OFF1(elt_ins);
  assign e_off2 = ELT_A_OFF2(elt_ins);
  assign e_s1 = ELT_S1(elt_ins);
  assign e_s2 = ELT_S2(elt_ins);
  assign e_so = ELT_SO(elt_ins);
  assign e_ls = ELT_LEFT_SHIFT(elt_ins);

  always_ff @(posedge clk) begin
    if (rst) begin
      state <= S_IDLE;
      fin_ack <= 1'b0;
      elt_ack <= 1'b0;
      d_valid <= 1'b0;
      iss_done <= 1'b1;
      latch_cnt <= '0;
      drain_cnt <= '0;
      pass <= PASS_FINAL;
      is_elt <= 1'b0;
    end else begin
      fin_ack <= 1'b0;
      elt_ack <= 1'b0;
      d_valid <= issuing;
      d_pix <= iss_pix[ACC_AW-1:0];
      d_half <= iss_half;
      case (state)
        S_IDLE: begin
          if (fin_req) begin
            state <= S_LATCH;
            latch_cnt <= '0;
            is_elt <= 1'b0;
            pass <= PASS_FINAL;
            acc_bank_r <= fin_acc_bank;
            o_bank_r <= fin_o_bank;
            o_line_r <= fin_o_line;
            pixels_r <= fin_pixels;
            out_zp_r <= {{24{fin_out_zp[7]}}, fin_out_zp};
            act_min_r <= {{24{fin_act_min[7]}}, fin_act_min};
            act_max_r <= {{24{fin_act_max[7]}}, fin_act_max};
            use_lut_r <= fin_use_lut;
            p_bank_r <= fin_p_bank;
            p_line_r <= fin_p_line;
          end else if (elt_req) begin
            state <= S_RUN;
            is_elt <= 1'b1;
            pass <= PASS_ELT1;
            iss_done <= 1'b0;
            iss_pix <= '0;
            iss_half <= 1'b0;
            elt_ack <= 1'b1;
            iss_aline <= e_off1[A_AW+3:4];
            acc_bank_r <= e_acc_bank[0];
            o_bank_r <= e_o_bank[0];
            o_line_r <= e_o_off[O_AW+3:4];
            pixels_r <= e_pixels[ACC_AW:0];
            out_zp_r <= e_zp;
            act_min_r <= e_min;
            act_max_r <= e_max;
            use_lut_r <= e_flags[2];
            elt_bank1 <= e_b1[0];
            elt_bank2 <= e_b2[0];
            elt_line1 <= e_off1[A_AW+3:4];
            elt_line2 <= e_off2[A_AW+3:4];
            elt_off1 <= ELT_IN_OFF1(elt_ins);
            elt_off2 <= ELT_IN_OFF2(elt_ins);
            elt_m1 <= ELT_M1(elt_ins);
            elt_m2 <= ELT_M2(elt_ins);
            elt_mo <= ELT_MO(elt_ins);
            elt_s1 <= e_s1[7:0];
            elt_s2 <= e_s2[7:0];
            elt_so <= e_so[7:0];
            elt_ls <= e_ls[4:0];
          end
        end
        S_LATCH: begin
          if (latch_cnt < 4'd12) latch_cnt <= latch_cnt + 4'd1;
          else if (!latch_rd_v) begin
            state <= S_RUN;
            fin_ack <= 1'b1;
            iss_done <= 1'b0;
            iss_pix <= '0;
            iss_half <= 1'b0;
          end
        end
        S_RUN: begin
          if (!iss_done) begin
            iss_half <= ~iss_half;
            if (iss_half) begin
              iss_pix <= iss_pix + 1'b1;
              iss_aline <= iss_aline + A_AW'(1);
              if (iss_pix + 1'b1 == pixels_r) begin
                iss_done <= 1'b1;
                drain_cnt <= 5'(LAT + 6);
              end
            end
          end else if (drain_cnt != '0) begin
            drain_cnt <= drain_cnt - 5'd1;
          end else begin
            state <= S_DRAIN;
          end
        end
        S_DRAIN: begin
          if (is_elt && pass != PASS_ELT3) begin
            pass <= pass + 2'd1;
            iss_aline <= elt_line2;
            state <= S_RUN;
            iss_done <= 1'b0;
            iss_pix <= '0;
            iss_half <= 1'b0;
          end else begin
            state <= S_IDLE;
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
