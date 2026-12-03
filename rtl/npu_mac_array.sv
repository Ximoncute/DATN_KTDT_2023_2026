module npu_mac_array #(
  parameter int N = 16,
  parameter int RW = $clog2(N),
  parameter int DSP_PAIRS = 88
) (
  input  logic            clk,
  input  logic            in_valid,
  input  logic [N*8-1:0]  in_act,
  input  logic            in_wsel_early,
  input  logic            w_wr,
  input  logic            w_bank,
  input  logic            w_diag,
  input  logic [RW-1:0]   w_row,
  input  logic [N*8-1:0]  w_data,
  output logic            out_valid,
  output logic [N*32-1:0] out_sum,
  output logic [N*8-1:0]  out_act
);
  localparam int PAIRS = N / 2;

  logic signed [7:0] wreg [2][N][N];
  logic signed [7:0] wcur [N][N];
  logic signed [7:0] wmid [N][N];
  logic signed [7:0] act_s1 [N];
  logic signed [16:0] pair_s3 [PAIRS][N];
  logic signed [19:0] half_c [N][2];
  logic signed [19:0] half_s4 [N][2];
  logic signed [19:0] sum_s5 [N];
  logic [N*8-1:0] act_d1, act_d2, act_d3, act_d4, act_d5;
  logic v1, v2, v3, v4, v5;
  logic w_diag_q;
  logic w_row_en [2][N];
  logic [N*8-1:0] w_data_q;

  always_ff @(posedge clk) begin
    w_diag_q <= w_diag;
    w_data_q <= w_data;
    for (int b = 0; b < 2; b++)
      for (int ci = 0; ci < N; ci++) w_row_en[b][ci] <= w_wr && (w_bank == 1'(b)) && (w_diag || RW'(ci) == w_row);
    for (int b = 0; b < 2; b++)
      for (int ci = 0; ci < N; ci++)
        if (w_row_en[b][ci])
          for (int co = 0; co < N; co++) wreg[b][ci][co] <= (!w_diag_q || ci == co) ? w_data_q[co*8 +: 8] : 8'sd0;
  end

  always_ff @(posedge clk) begin
    v1 <= in_valid;
    act_d1 <= in_act;
    for (int ci = 0; ci < N; ci++) begin
      act_s1[ci] <= in_act[ci*8 +: 8];
      for (int co = 0; co < N; co++) begin
        wcur[ci][co] <= wreg[in_wsel_early][ci][co];
        wmid[ci][co] <= wcur[ci][co];
      end
    end
  end

  genvar gk, gc;
  generate
    for (gk = 0; gk < PAIRS; gk++) begin : g_pair
      for (gc = 0; gc < N; gc++) begin : g_col
        if (gk * N + gc < DSP_PAIRS) begin : g_dsp
          logic signed [7:0] a0_r, a1_r, w0_r, w1_r;
          always_ff @(posedge clk) begin
            a0_r <= act_s1[2*gk];
            a1_r <= act_s1[2*gk+1];
            w0_r <= wmid[2*gk][gc];
            w1_r <= wmid[2*gk+1][gc];
            pair_s3[gk][gc] <= a0_r * w0_r + a1_r * w1_r;
          end
        end else begin : g_alm
          npu_mac_pair_alm u_pair (
            .clk(clk), .a0(act_s1[2*gk]), .w0(wmid[2*gk][gc]), .a1(act_s1[2*gk+1]), .w1(wmid[2*gk+1][gc]), .sum(pair_s3[gk][gc]));
        end
      end
    end
  endgenerate

  always_comb begin
    for (int co = 0; co < N; co++) begin
      for (int h = 0; h < 2; h++) begin
        half_c[co][h] = 20'sd0;
        for (int k = h * (PAIRS / 2); k < (h + 1) * (PAIRS / 2); k++)
          half_c[co][h] = half_c[co][h] + {{3{pair_s3[k][co][16]}}, pair_s3[k][co]};
      end
    end
  end

  always_ff @(posedge clk) begin
    v2 <= v1;
    act_d2 <= act_d1;
    v3 <= v2;
    act_d3 <= act_d2;
    v4 <= v3;
    act_d4 <= act_d3;
    for (int co = 0; co < N; co++)
      for (int h = 0; h < 2; h++) half_s4[co][h] <= half_c[co][h];
    v5 <= v4;
    act_d5 <= act_d4;
    for (int co = 0; co < N; co++) sum_s5[co] <= half_s4[co][0] + half_s4[co][1];
  end

  always_comb begin
    out_valid = v5;
    out_act = act_d5;
    for (int co = 0; co < N; co++) out_sum[co*32 +: 32] = {{12{sum_s5[co][19]}}, sum_s5[co]};
  end
endmodule

module npu_mac_pair_alm (
  input  logic               clk,
  input  logic signed [7:0]  a0,
  input  logic signed [7:0]  w0,
  input  logic signed [7:0]  a1,
  input  logic signed [7:0]  w1,
  output logic signed [16:0] sum
);
  logic signed [11:0] lo0_c, hi0_c, lo1_c, hi1_c;
  logic signed [11:0] lo0, hi0, lo1, hi1;

  always_comb begin
    lo0_c = 12'sd0;
    lo1_c = 12'sd0;
    hi0_c = 12'sd0;
    hi1_c = 12'sd0;
    for (int i = 0; i < 4; i++) begin
      if (a0[i]) lo0_c = lo0_c + ({{4{w0[7]}}, w0} <<< i);
      if (a1[i]) lo1_c = lo1_c + ({{4{w1[7]}}, w1} <<< i);
    end
    for (int i = 0; i < 3; i++) begin
      if (a0[4+i]) hi0_c = hi0_c + ({{4{w0[7]}}, w0} <<< i);
      if (a1[4+i]) hi1_c = hi1_c + ({{4{w1[7]}}, w1} <<< i);
    end
    if (a0[7]) hi0_c = hi0_c - ({{4{w0[7]}}, w0} <<< 3);
    if (a1[7]) hi1_c = hi1_c - ({{4{w1[7]}}, w1} <<< 3);
  end

  always_ff @(posedge clk) begin
    lo0 <= lo0_c;
    hi0 <= hi0_c;
    lo1 <= lo1_c;
    hi1 <= hi1_c;
    sum <= {{5{lo0[11]}}, lo0} + {{1{hi0[11]}}, hi0, 4'd0} + {{5{lo1[11]}}, lo1} + {{1{hi1[11]}}, hi1, 4'd0};
  end
endmodule
