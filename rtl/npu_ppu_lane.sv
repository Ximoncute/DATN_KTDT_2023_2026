module npu_ppu_lane (
  input  logic               clk,
  input  logic               in_valid,
  input  logic signed [31:0] in_src,
  input  logic signed [31:0] in_bias,
  input  logic [4:0]         in_preshift,
  input  logic signed [31:0] in_mult,
  input  logic signed [7:0]  in_shift,
  output logic               out_valid,
  output logic signed [31:0] out_val
);
  logic v1, v2, v3, v4, v5, v6, v7, v8, v9, v10;
  logic signed [31:0] val_s1;
  logic signed [31:0] mult_s1, mult_s2;
  logic [5:0] left_s1;
  logic [4:0] rs_s1, rs_s2, rs_s3, rs_s4, rs_s5, rs_s6, rs_s7;
  logic signed [31:0] shifted_s2;
  logic signed [63:0] prod_s3, prod_s4, prod_s5;
  logic signed [63:0] nudged_s6;
  logic ovf_s6;
  logic signed [31:0] high_s7;
  logic [31:0] mask_s7;
  logic signed [31:0] quot_s8, quot_s9;
  logic [31:0] rem_s8, thr_s8;
  logic round_s9;
  logic signed [31:0] res_s10;

  logic signed [63:0] adj_c;

  always_comb begin
    adj_c = (nudged_s6 < 64'sd0) ? (nudged_s6 + 64'sd2147483647) : nudged_s6;
  end

  always_ff @(posedge clk) begin
    v1 <= in_valid;
    val_s1 <= in_src + in_bias;
    mult_s1 <= in_mult;
    left_s1 <= {1'b0, in_preshift} + ((in_shift > 8'sd0) ? in_shift[5:0] : 6'd0);
    rs_s1 <= (in_shift > 8'sd0) ? 5'd0 : (5'd0 - in_shift[4:0]);

    v2 <= v1;
    shifted_s2 <= (left_s1 > 6'd31) ? 32'sd0 : (val_s1 <<< left_s1[4:0]);
    rs_s2 <= rs_s1;
    mult_s2 <= mult_s1;

    v3 <= v2;
    prod_s3 <= shifted_s2 * mult_s2;
    rs_s3 <= rs_s2;

    v4 <= v3;
    prod_s4 <= prod_s3;
    rs_s4 <= rs_s3;

    v5 <= v4;
    prod_s5 <= prod_s4;
    rs_s5 <= rs_s4;

    v6 <= v5;
    nudged_s6 <= prod_s5 + ((prod_s5 >= 64'sd0) ? 64'sd1073741824 : -64'sd1073741823);
    ovf_s6 <= prod_s5 == 64'sh4000000000000000;
    rs_s6 <= rs_s5;

    v7 <= v6;
    high_s7 <= ovf_s6 ? 32'sh7fffffff : adj_c[62:31];
    mask_s7 <= (32'd1 << rs_s6) - 32'd1;
    rs_s7 <= rs_s6;

    v8 <= v7;
    quot_s8 <= high_s7 >>> rs_s7;
    rem_s8 <= high_s7 & mask_s7;
    thr_s8 <= (mask_s7 >> 1) + {31'd0, high_s7[31]};

    v9 <= v8;
    quot_s9 <= quot_s8;
    round_s9 <= rem_s8 > thr_s8;

    v10 <= v9;
    res_s10 <= quot_s9 + (round_s9 ? 32'sd1 : 32'sd0);
  end

  assign out_valid = v10;
  assign out_val = res_s10;
endmodule
