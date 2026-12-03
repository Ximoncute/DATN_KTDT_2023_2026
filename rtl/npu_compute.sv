module npu_compute #(
  parameter int N = 16,
  parameter int ACC_AW = 9,
  parameter int A_AW = 12,
  parameter int W_AW = 11,
  parameter int P_AW = 7,
  parameter int O_AW = 9
) (
  input  logic              clk,
  input  logic              rst,
  input  logic              start,
  input  logic [511:0]      ins,
  output logic              done,
  output logic              active,
  output logic              acc_bank_sel,
  output logic              mac_busy,

  output logic              a_rd_en,
  output logic              a_rd_bank,
  output logic [A_AW-1:0]   a_rd_addr,
  input  logic [127:0]      a_rd_data,

  output logic              w_rd_en,
  output logic              w_rd_bank,
  output logic [W_AW-1:0]   w_rd_addr,
  input  logic [127:0]      w_rd_data,

  output logic              acc_rd_en,
  output logic [ACC_AW-1:0] acc_rd_addr,
  input  logic [N*32-1:0]   acc_rd_data,
  output logic              acc_wr_en,
  output logic [ACC_AW-1:0] acc_wr_addr,
  output logic [N*32-1:0]   acc_wr_data,

  output logic              fin_req,
  output logic              fin_o_bank,
  output logic [O_AW-1:0]   fin_o_line,
  output logic [ACC_AW:0]   fin_pixels,
  output logic [7:0]        fin_out_zp,
  output logic [7:0]        fin_act_min,
  output logic [7:0]        fin_act_max,
  output logic              fin_use_lut,
  output logic              fin_p_bank,
  output logic [P_AW-1:0]   fin_p_line,
  input  logic              fin_ack
);
  import npu_isa_pkg::*;

  localparam int LOAD_DELAY = 2;
  localparam int MIN_SLOT = 6;
  localparam int DRAIN = 14;

  typedef enum logic [2:0] {S_IDLE, S_SETUP, S_LOAD0, S_RUN, S_DRAIN, S_FIN} state_t;
  state_t state;

  logic [31:0] f_a_off, f_in_w, f_in_h, f_cin_blk, f_kh, f_kw, f_sy, f_sx, f_dy, f_dx, f_out_w, f_out_h;
  logic [31:0] f_pad_t, f_pad_l, f_up, f_pad_value, f_min, f_max, f_zp, f_w_off, f_p_off, f_o_off;
  logic [31:0] f_a_bank, f_w_bank, f_p_bank, f_o_bank, f_acc_bank, f_cbs, f_flags, f_opc;

  logic is_conv, is_dw, is_pool, flag_clear, flag_fin, flag_lut;
  logic a_bank_r, w_bank_r;
  logic [7:0] pad_value_r;
  logic [15:0] in_w, in_h, out_w, out_h;
  logic [7:0] cin_blk;
  logic [3:0] kh, kw, sy, sx, dy, dx, up;
  logic [7:0] pad_t, pad_l;
  logic signed [31:0] cbs_l, a_line0;
  logic [W_AW-1:0] w_line0;
  logic [ACC_AW:0] pixels;
  logic [15:0] up_mask;

  logic [3:0] mul_step;
  logic signed [31:0] sy_w, dy_w, padt_w;

  logic t_first, t_last, n_last;
  logic [3:0] t_ky, t_kx;
  logic [7:0] t_cb;
  logic [7:0] tap_idx;
  logic signed [31:0] t_ix0, t_iy0, t_row0, t_cbase;
  logic [W_AW-1:0] t_wline;
  logic t_wsel;

  logic [ACC_AW:0] p_cnt;
  logic [15:0] p_ox, p_oy, p_subx, p_suby;
  logic signed [31:0] p_ix, p_iy, p_roww;
  logic issue_done;
  logic [15:0] slot_cnt;

  logic ld_active;
  logic [4:0] ld_cnt;
  logic [4:0] ld_total;
  logic [W_AW-1:0] ld_line;
  logic ld_bank;
  logic ld_diag;
  logic [LOAD_DELAY:0] ld_wait;
  logic ld_rd_v;
  logic [3:0] ld_rd_row;
  logic ld_rd_bank, ld_rd_diag;
  logic next_loaded;
  logic [3:0] drain_cnt;

  logic signed [31:0] n_ix0, n_iy0, n_row0, n_cbase;
  logic [3:0] n_ky, n_kx;
  logic [7:0] n_cb, n_tap;
  logic [W_AW-1:0] n_wline;

  logic g_valid, g_pad, g_first, g_wsel;
  logic [A_AW-1:0] g_addr;
  logic [ACC_AW-1:0] g_pix;
  logic signed [31:0] g_addr_c;

  logic r_valid, r_pad, r_first, r_wsel;
  logic [ACC_AW-1:0] r_pix;
  logic [127:0] r_act;

  logic [N*32-1:0] acc_q, acc_new;
  logic [ACC_AW-1:0] pp [5];
  logic pf [5];

  logic mac_out_v;
  logic [N*32-1:0] mac_sum;
  logic [N*8-1:0] mac_act;

  logic mac_w_wr;
  logic [3:0] mac_w_row;

  assign f_a_off = CONV_A_OFF(ins);
  assign f_in_w = CONV_IN_W(ins);
  assign f_in_h = CONV_IN_H(ins);
  assign f_cin_blk = CONV_CIN_BLK(ins);
  assign f_kh = CONV_KH(ins);
  assign f_kw = CONV_KW(ins);
  assign f_sy = CONV_STRIDE_Y(ins);
  assign f_sx = CONV_STRIDE_X(ins);
  assign f_dy = CONV_DIL_Y(ins);
  assign f_dx = CONV_DIL_X(ins);
  assign f_out_w = CONV_OUT_W(ins);
  assign f_out_h = CONV_OUT_H(ins);
  assign f_pad_t = CONV_PAD_T(ins);
  assign f_pad_l = CONV_PAD_L(ins);
  assign f_up = CONV_UP_SHIFT(ins);
  assign f_pad_value = CONV_PAD_VALUE(ins);
  assign f_min = CONV_ACT_MIN(ins);
  assign f_max = CONV_ACT_MAX(ins);
  assign f_zp = CONV_OUT_ZP(ins);
  assign f_w_off = CONV_W_OFF(ins);
  assign f_p_off = CONV_P_OFF(ins);
  assign f_o_off = CONV_O_OFF(ins);
  assign f_a_bank = CONV_A_BANK(ins);
  assign f_w_bank = CONV_W_BANK(ins);
  assign f_p_bank = CONV_P_BANK(ins);
  assign f_o_bank = CONV_O_BANK(ins);
  assign f_acc_bank = CONV_ACC_BANK(ins);
  assign f_cbs = CONV_A_CB_STRIDE(ins);
  assign f_flags = COMMON_FLAGS(ins);
  assign f_opc = COMMON_OPC(ins);

  assign active = (state != S_IDLE) && (state != S_FIN);
  assign mac_busy = g_valid;

  always_comb begin
    n_ky = t_ky;
    n_kx = t_kx;
    n_cb = t_cb + 8'd1;
    n_tap = tap_idx;
    n_ix0 = t_ix0;
    n_iy0 = t_iy0;
    n_row0 = t_row0;
    n_cbase = t_cbase + cbs_l;
    if (n_cb == cin_blk) begin
      n_cb = 8'd0;
      n_cbase = a_line0;
      n_tap = tap_idx + 8'd1;
      if (t_kx + 4'd1 == kw) begin
        n_kx = 4'd0;
        n_ix0 = -$signed({24'd0, pad_l});
        n_ky = t_ky + 4'd1;
        n_iy0 = t_iy0 + $signed({28'd0, dy});
        n_row0 = t_row0 + dy_w;
      end else begin
        n_kx = t_kx + 4'd1;
        n_ix0 = t_ix0 + $signed({28'd0, dx});
      end
    end
    n_wline = is_conv ? (t_wline + W_AW'(16)) : (w_line0 + W_AW'(n_tap));
    t_last = (t_cb + 8'd1 == cin_blk) && (t_kx + 4'd1 == kw) && (t_ky + 4'd1 == kh);
    n_last = (n_cb + 8'd1 == cin_blk) && (n_kx + 4'd1 == kw) && (n_ky + 4'd1 == kh);
  end

  always_comb begin
    g_addr_c = t_cbase + p_roww + p_ix;
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      state <= S_IDLE;
      done <= 1'b0;
      fin_req <= 1'b0;
      g_valid <= 1'b0;
      ld_active <= 1'b0;
      ld_rd_v <= 1'b0;
      issue_done <= 1'b1;
    end else begin
      done <= 1'b0;
      g_valid <= 1'b0;
      ld_rd_v <= 1'b0;
      case (state)
        S_IDLE: begin
          if (start) begin
            is_conv <= f_opc[7:0] == OPC_CONV;
            is_dw <= f_opc[7:0] == OPC_DWCONV;
            is_pool <= f_opc[7:0] == OPC_POOLMAX;
            flag_clear <= f_flags[0];
            flag_fin <= f_flags[1];
            flag_lut <= f_flags[2];
            a_bank_r <= f_a_bank[0];
            w_bank_r <= f_w_bank[0];
            acc_bank_sel <= f_acc_bank[0];
            pad_value_r <= f_pad_value[7:0];
            in_w <= f_in_w[15:0];
            in_h <= f_in_h[15:0];
            out_w <= f_out_w[15:0];
            out_h <= f_out_h[15:0];
            cin_blk <= f_cin_blk[7:0];
            kh <= f_kh[3:0];
            kw <= f_kw[3:0];
            sy <= f_sy[3:0];
            sx <= f_sx[3:0];
            dy <= f_dy[3:0];
            dx <= f_dx[3:0];
            up <= f_up[3:0];
            up_mask <= (16'd1 << f_up[3:0]) - 16'd1;
            pad_t <= f_pad_t[7:0];
            pad_l <= f_pad_l[7:0];
            cbs_l <= $signed({4'd0, f_cbs[31:4]});
            a_line0 <= $signed({4'd0, f_a_off[31:4]});
            w_line0 <= f_w_off[W_AW+3:4];
            pixels <= '0;
            fin_o_bank <= f_o_bank[0];
            fin_o_line <= f_o_off[O_AW+3:4];
            fin_out_zp <= f_zp[7:0];
            fin_act_min <= f_min[7:0];
            fin_act_max <= f_max[7:0];
            fin_use_lut <= f_flags[2];
            fin_p_bank <= f_p_bank[0];
            fin_p_line <= f_p_off[P_AW+3:4];
            sy_w <= '0;
            dy_w <= '0;
            padt_w <= '0;
            mul_step <= '0;
            state <= S_SETUP;
          end
        end
        S_SETUP: begin
          if (mul_step < 4'd10 && out_h[mul_step]) pixels <= pixels + ((ACC_AW+1)'(out_w) << mul_step);
          if (mul_step < 4'd15) begin
            if (mul_step < 4'd4 && sy[mul_step[1:0]]) sy_w <= sy_w + ($signed({16'd0, in_w}) <<< mul_step);
            if (mul_step < 4'd4 && dy[mul_step[1:0]]) dy_w <= dy_w + ($signed({16'd0, in_w}) <<< mul_step);
            if (mul_step < 4'd8 && pad_t[mul_step[2:0]]) padt_w <= padt_w + ($signed({16'd0, in_w}) <<< mul_step);
            mul_step <= mul_step + 4'd1;
          end else begin
            t_first <= 1'b1;
            t_ky <= '0;
            t_kx <= '0;
            t_cb <= '0;
            tap_idx <= '0;
            t_ix0 <= -$signed({24'd0, pad_l});
            t_iy0 <= -$signed({24'd0, pad_t});
            t_row0 <= -padt_w;
            t_cbase <= a_line0;
            t_wline <= w_line0;
            t_wsel <= 1'b0;
            state <= S_LOAD0;
            ld_active <= !is_pool;
            ld_cnt <= '0;
            ld_total <= is_conv ? 5'd16 : 5'd1;
            ld_line <= w_line0;
            ld_bank <= 1'b0;
            ld_diag <= is_dw;
            ld_wait <= '0;
          end
        end
        S_LOAD0: begin
          if (!ld_active && !ld_rd_v) begin
            state <= S_RUN;
            p_cnt <= '0;
            p_ox <= '0;
            p_oy <= '0;
            p_subx <= '0;
            p_suby <= '0;
            p_ix <= t_ix0;
            p_iy <= t_iy0;
            p_roww <= t_row0;
            issue_done <= 1'b0;
            slot_cnt <= '0;
            next_loaded <= is_pool || t_last;
            if (!is_pool && !t_last) begin
              ld_active <= 1'b1;
              ld_cnt <= '0;
              ld_line <= n_wline;
              ld_bank <= 1'b1;
              ld_wait <= LOAD_DELAY[LOAD_DELAY:0];
            end
          end
        end
        S_RUN: begin
          slot_cnt <= slot_cnt + 16'd1;
          if (!issue_done) begin
            g_valid <= 1'b1;
            g_pad <= (p_iy < 0) || (p_iy >= $signed({16'd0, in_h})) || (p_ix < 0) || (p_ix >= $signed({16'd0, in_w}));
            g_addr <= g_addr_c[A_AW-1:0];
            g_pix <= p_cnt[ACC_AW-1:0];
            g_first <= flag_clear && t_first;
            g_wsel <= t_wsel;
            p_cnt <= p_cnt + 1'b1;
            if (p_cnt + 1'b1 == pixels) issue_done <= 1'b1;
            if (p_ox + 16'd1 == out_w) begin
              p_ox <= '0;
              p_subx <= '0;
              p_ix <= t_ix0;
              p_oy <= p_oy + 16'd1;
              if ((p_suby & up_mask) == up_mask) begin
                p_suby <= '0;
                p_iy <= p_iy + $signed({28'd0, sy});
                p_roww <= p_roww + sy_w;
              end else begin
                p_suby <= p_suby + 16'd1;
              end
            end else begin
              p_ox <= p_ox + 16'd1;
              if ((p_subx & up_mask) == up_mask) begin
                p_subx <= '0;
                p_ix <= p_ix + $signed({28'd0, sx});
              end else begin
                p_subx <= p_subx + 16'd1;
              end
            end
          end
          if (ld_active == 1'b0 && ld_rd_v == 1'b0) next_loaded <= 1'b1;
          if (issue_done && (next_loaded || (!ld_active && !ld_rd_v)) && slot_cnt >= 16'(MIN_SLOT)) begin
            if (t_last) begin
              state <= S_DRAIN;
              drain_cnt <= 4'(DRAIN);
            end else begin
              t_first <= 1'b0;
              t_ky <= n_ky;
              t_kx <= n_kx;
              t_cb <= n_cb;
              tap_idx <= n_tap;
              t_ix0 <= n_ix0;
              t_iy0 <= n_iy0;
              t_row0 <= n_row0;
              t_cbase <= n_cbase;
              t_wline <= n_wline;
              t_wsel <= ~t_wsel;
              p_cnt <= '0;
              p_ox <= '0;
              p_oy <= '0;
              p_subx <= '0;
              p_suby <= '0;
              p_ix <= n_ix0;
              p_iy <= n_iy0;
              p_roww <= n_row0;
              issue_done <= 1'b0;
              slot_cnt <= '0;
              if (!is_pool && !n_last) begin
                next_loaded <= 1'b0;
                ld_active <= 1'b1;
                ld_cnt <= '0;
                ld_line <= is_conv ? (t_wline + W_AW'(32)) : (t_wline + W_AW'(2));
                ld_bank <= t_wsel;
                ld_wait <= LOAD_DELAY[LOAD_DELAY:0];
              end else begin
                next_loaded <= 1'b1;
              end
            end
          end
        end
        S_DRAIN: begin
          if (drain_cnt != '0) drain_cnt <= drain_cnt - 4'd1;
          else if (flag_fin) begin
            state <= S_FIN;
            fin_req <= 1'b1;
          end else begin
            state <= S_IDLE;
            done <= 1'b1;
          end
        end
        S_FIN: begin
          if (fin_ack) begin
            fin_req <= 1'b0;
            state <= S_IDLE;
            done <= 1'b1;
          end
        end
        default: state <= S_IDLE;
      endcase

      if (ld_active) begin
        if (ld_wait != '0) begin
          ld_wait <= ld_wait - 1'b1;
        end else begin
          ld_rd_v <= 1'b1;
          ld_rd_row <= ld_cnt[3:0];
          ld_rd_bank <= ld_bank;
          ld_rd_diag <= ld_diag;
          ld_cnt <= ld_cnt + 5'd1;
          ld_line <= ld_line + W_AW'(1);
          if (ld_cnt + 5'd1 == ld_total) ld_active <= 1'b0;
        end
      end
    end
  end

  assign w_rd_en = ld_active && (ld_wait == '0);
  assign w_rd_bank = w_bank_r;
  assign w_rd_addr = ld_line;

  assign a_rd_en = g_valid;
  assign a_rd_bank = a_bank_r;
  assign a_rd_addr = g_addr;

  always_ff @(posedge clk) begin
    if (rst) r_valid <= 1'b0;
    else r_valid <= g_valid;
    r_pad <= g_pad;
    r_first <= g_first;
    r_wsel <= g_wsel;
    r_pix <= g_pix;
  end

  assign r_act = r_pad ? {16{pad_value_r}} : a_rd_data;

  npu_mac_array #(.N(N)) u_mac (
    .clk(clk), .in_valid(r_valid), .in_act(r_act), .in_wsel_early(g_wsel),
    .w_wr(ld_rd_v), .w_bank(ld_rd_bank), .w_diag(ld_rd_diag), .w_row(ld_rd_row), .w_data(w_rd_data),
    .out_valid(mac_out_v), .out_sum(mac_sum), .out_act(mac_act));

  always_ff @(posedge clk) begin
    pp[0] <= r_pix;
    pf[0] <= r_first;
    for (int i = 1; i < 5; i++) begin
      pp[i] <= pp[i-1];
      pf[i] <= pf[i-1];
    end
    acc_q <= acc_rd_data;
  end

  assign acc_rd_en = 1'b1;
  assign acc_rd_addr = pp[2];

  always_comb begin
    for (int c = 0; c < N; c++) begin
      if (is_pool) begin
        if (pf[4] || $signed(acc_q[c*32 +: 32]) < $signed({{24{mac_act[c*8+7]}}, mac_act[c*8 +: 8]}))
          acc_new[c*32 +: 32] = {{24{mac_act[c*8+7]}}, mac_act[c*8 +: 8]};
        else
          acc_new[c*32 +: 32] = acc_q[c*32 +: 32];
      end else begin
        acc_new[c*32 +: 32] = pf[4] ? mac_sum[c*32 +: 32] : (acc_q[c*32 +: 32] + mac_sum[c*32 +: 32]);
      end
    end
  end

  always_ff @(posedge clk) begin
    if (rst) acc_wr_en <= 1'b0;
    else acc_wr_en <= mac_out_v;
    acc_wr_addr <= pp[4];
    acc_wr_data <= acc_new;
  end

  assign fin_pixels = pixels;
endmodule
