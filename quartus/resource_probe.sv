module resource_probe #(
  parameter int N = 16,
  parameter int PPU_LANES = 8,
  parameter int A_LINES = 4096,
  parameter int W_LINES = 2048,
  parameter int P_LINES = 128,
  parameter int O_LINES = 1024,
  parameter int ACC_DEPTH = 1024
) (
  input  logic clk,
  input  logic rst_n,
  output logic probe_out
);
  localparam int AAW = $clog2(A_LINES);
  localparam int WAW = $clog2(W_LINES);
  localparam int PAW = $clog2(P_LINES);
  localparam int OAW = $clog2(O_LINES);
  localparam int CAW = $clog2(ACC_DEPTH);

  genvar gb, gc, gl;

  logic [127:0] lfsr;
  logic [31:0] cnt;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      lfsr <= 128'h1;
      cnt <= '0;
    end else begin
      lfsr <= {lfsr[126:0], lfsr[127] ^ lfsr[125] ^ lfsr[100] ^ lfsr[98]};
      cnt <= cnt + 32'd1;
    end
  end

  logic [127:0] a_q [2];
  logic [127:0] w_q [2];
  logic [127:0] p_q [2];
  generate
    for (gb = 0; gb < 2; gb++) begin : g_banks
      npu_ram_sdp #(.WIDTH(128), .DEPTH(A_LINES)) u_a (
        .clk(clk), .wr_en(lfsr[gb]), .wr_addr(lfsr[40 +: AAW]), .wr_data(lfsr ^ {4{cnt}}),
        .rd_en(1'b1), .rd_addr(cnt[AAW-1:0] ^ AAW'(gb)), .rd_data(a_q[gb]));
      npu_ram_sdp #(.WIDTH(128), .DEPTH(W_LINES)) u_w (
        .clk(clk), .wr_en(lfsr[2+gb]), .wr_addr(lfsr[60 +: WAW]), .wr_data(~lfsr),
        .rd_en(1'b1), .rd_addr(cnt[WAW+3:4] ^ WAW'(gb)), .rd_data(w_q[gb]));
      npu_ram_sdp #(.WIDTH(128), .DEPTH(P_LINES)) u_p (
        .clk(clk), .wr_en(lfsr[4+gb]), .wr_addr(lfsr[80 +: PAW]), .wr_data({lfsr[63:0], lfsr[127:64]}),
        .rd_en(1'b1), .rd_addr(cnt[PAW+1:2]), .rd_data(p_q[gb]));
    end
  endgenerate

  logic [N*32-1:0] mac_sum;
  logic [N*8-1:0] mac_act;
  logic mac_valid;
  npu_mac_array #(.N(N)) u_mac (
    .clk(clk), .in_valid(lfsr[7]), .in_act(cnt[20] ? a_q[1] : a_q[0]), .in_wsel(cnt[12]),
    .w_wr(lfsr[8]), .w_bank(lfsr[9]), .w_diag(lfsr[10]), .w_row(lfsr[14:11]),
    .w_data(cnt[21] ? w_q[1] : w_q[0]), .out_valid(mac_valid), .out_sum(mac_sum), .out_act(mac_act));

  logic [CAW-1:0] acc_rd_addr;
  logic [CAW-1:0] acc_wr_addr [4];
  logic acc_bank_sel;
  logic [31:0] acc_q [2][N];
  logic [31:0] acc_new [N];
  always_ff @(posedge clk) begin
    acc_rd_addr <= cnt[CAW-1:0];
    acc_wr_addr[0] <= acc_rd_addr;
    for (int i = 1; i < 4; i++) acc_wr_addr[i] <= acc_wr_addr[i-1];
    acc_bank_sel <= cnt[22];
    for (int co = 0; co < N; co++)
      acc_new[co] <= lfsr[20] ? mac_sum[co*32 +: 32] : (acc_q[acc_bank_sel][co] + mac_sum[co*32 +: 32]);
  end
  generate
    for (gb = 0; gb < 2; gb++) begin : g_accb
      for (gc = 0; gc < N; gc++) begin : g_acc
        npu_ram_sdp #(.WIDTH(32), .DEPTH(ACC_DEPTH)) u_acc (
          .clk(clk), .wr_en(mac_valid && (acc_bank_sel == gb)), .wr_addr(acc_wr_addr[3]), .wr_data(acc_new[gc]),
          .rd_en(1'b1), .rd_addr(acc_rd_addr ^ CAW'(gb)), .rd_data(acc_q[gb][gc]));
      end
    end
  endgenerate

  logic [31:0] ppu_out [PPU_LANES];
  logic ppu_valid [PPU_LANES];
  generate
    for (gl = 0; gl < PPU_LANES; gl++) begin : g_ppu
      npu_ppu_lane u_lane (
        .clk(clk), .in_valid(lfsr[30]),
        .in_src(cnt[0] ? acc_q[cnt[23]][gl + PPU_LANES] : acc_q[cnt[23]][gl]),
        .in_bias(p_q[0][gl*12 +: 32]), .in_preshift(cnt[2] ? 5'd20 : 5'd0),
        .in_mult(p_q[1][gl*12 +: 32]), .in_shift(p_q[1][gl*8+60 +: 8]),
        .out_valid(ppu_valid[gl]), .out_val(ppu_out[gl]));
    end
  endgenerate

  logic [7:0] post [PPU_LANES];
  logic [7:0] lut_q [PPU_LANES];
  logic signed [7:0] act_min, act_max, zp;
  always_ff @(posedge clk) begin
    act_min <= lfsr[47:40];
    act_max <= lfsr[55:48];
    zp <= lfsr[63:56];
    for (int l = 0; l < PPU_LANES; l++) begin
      if ($signed(ppu_out[l]) + $signed({{24{zp[7]}}, zp}) < $signed({{24{act_min[7]}}, act_min})) post[l] <= act_min;
      else if ($signed(ppu_out[l]) + $signed({{24{zp[7]}}, zp}) > $signed({{24{act_max[7]}}, act_max})) post[l] <= act_max;
      else post[l] <= ppu_out[l][7:0] + zp;
    end
  end
  generate
    for (gl = 0; gl < PPU_LANES; gl++) begin : g_lut
      npu_ram_sdp #(.WIDTH(8), .DEPTH(256)) u_lut (
        .clk(clk), .wr_en(lfsr[90]), .wr_addr(lfsr[99:92]), .wr_data(lfsr[107:100]),
        .rd_en(1'b1), .rd_addr(post[gl] ^ 8'h80), .rd_data(lut_q[gl]));
    end
  endgenerate

  logic [127:0] o_line;
  logic o_half;
  always_ff @(posedge clk) begin
    o_half <= ~o_half;
    for (int l = 0; l < PPU_LANES; l++) begin
      if (o_half) o_line[(l+PPU_LANES)*8 +: 8] <= cnt[3] ? lut_q[l] : post[l];
      else o_line[l*8 +: 8] <= cnt[3] ? lut_q[l] : post[l];
    end
  end
  logic [127:0] o_q [2];
  generate
    for (gb = 0; gb < 2; gb++) begin : g_o
      npu_ram_sdp #(.WIDTH(128), .DEPTH(O_LINES)) u_o (
        .clk(clk), .wr_en(ppu_valid[0] && o_half && (cnt[24] == gb)), .wr_addr(cnt[OAW+4:5]), .wr_data(o_line),
        .rd_en(1'b1), .rd_addr(lfsr[110 +: OAW]), .rd_data(o_q[gb]));
    end
  endgenerate

  logic [127:0] fold;
  logic [127:0] fold_next;
  always_comb begin
    fold_next = o_q[0] ^ o_q[1] ^ mac_act ^ p_q[0] ^ p_q[1];
    for (int co = 0; co < N; co++)
      fold_next[co*8 +: 8] = fold_next[co*8 +: 8] ^ mac_sum[co*32 +: 8] ^ mac_sum[co*32+8 +: 8] ^ mac_sum[co*32+16 +: 8];
  end
  always_ff @(posedge clk) begin
    fold <= fold_next;
    probe_out <= ^fold;
  end
endmodule
