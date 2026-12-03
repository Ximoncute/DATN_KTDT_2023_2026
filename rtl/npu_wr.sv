module npu_wr #(
  parameter int DESC_DEPTH = 4,
  parameter int DATA_DEPTH = 8,
  parameter int RET_DEPTH = 8
) (
  input  logic          clk,
  input  logic          rst,

  input  logic          st_push,
  input  logic [511:0]  st_ins,
  output logic          st_full,
  output logic          st_done,
  output logic [3:0]    st_done_chan,

  output logic          o_rd_en,
  output logic          o_rd_bank,
  output logic [8:0]    o_rd_addr,
  input  logic [127:0]  o_rd_data,

  output logic [31:0]   m_address,
  output logic          m_write,
  output logic [4:0]    m_burstcount,
  output logic [127:0]  m_writedata,
  output logic [15:0]   m_byteenable,
  input  logic          m_waitrequest,
  input  logic          m_writeresponsevalid,

  output logic          beat_out
);
  import npu_isa_pkg::*;

  logic [511:0] desc_head;
  logic desc_empty, desc_full, desc_pop;
  logic [$clog2(DESC_DEPTH):0] desc_count;
  logic st_push_q;
  logic [511:0] st_ins_q;
  always_ff @(posedge clk) begin
    if (rst) st_push_q <= 1'b0;
    else st_push_q <= st_push;
    st_ins_q <= st_ins;
  end
  npu_fifo #(.WIDTH(512), .DEPTH(DESC_DEPTH)) u_desc (
    .clk(clk), .rst(rst), .push(st_push_q), .push_data(st_ins_q), .pop(desc_pop),
    .head(desc_head), .empty(desc_empty), .full(desc_full), .count(desc_count));
  assign st_full = ({1'b0, desc_count} + {{($clog2(DESC_DEPTH)+1){1'b0}}, st_push_q}) >= ($clog2(DESC_DEPTH)+2)'(DESC_DEPTH);

  localparam int DW = 128 + 1 + 5 + 32 + 1 + 4;
  logic [DW-1:0] dq_head, dq_push_data;
  logic dq_empty, dq_full, dq_push, dq_pop;
  logic [$clog2(DATA_DEPTH):0] dq_count;
  npu_fifo #(.WIDTH(DW), .DEPTH(DATA_DEPTH)) u_data (
    .clk(clk), .rst(rst), .push(dq_push), .push_data(dq_push_data), .pop(dq_pop),
    .head(dq_head), .empty(dq_empty), .full(dq_full), .count(dq_count));

  logic [19:0] ret_head, ret_push_data;
  logic ret_empty, ret_full, ret_push, ret_pop;
  logic [$clog2(RET_DEPTH):0] ret_count;
  npu_fifo #(.WIDTH(20), .DEPTH(RET_DEPTH)) u_ret (
    .clk(clk), .rst(rst), .push(ret_push), .push_data(ret_push_data), .pop(ret_pop),
    .head(ret_head), .empty(ret_empty), .full(ret_full), .count(ret_count));

  logic [31:0] h_ddr, h_sram, h_line_bytes, h_lines, h_ddr_stride, h_sram_stride, h_planes, h_ddr_pstride, h_sram_pstride, h_bank, h_chan;
  assign h_ddr = DMA_DDR_ADDR(desc_head);
  assign h_sram = DMA_SRAM_OFF(desc_head);
  assign h_line_bytes = DMA_LINE_BYTES(desc_head);
  assign h_lines = DMA_LINES(desc_head);
  assign h_ddr_stride = DMA_DDR_STRIDE(desc_head);
  assign h_sram_stride = DMA_SRAM_STRIDE(desc_head);
  assign h_planes = DMA_PLANES(desc_head);
  assign h_ddr_pstride = DMA_DDR_PLANE_STRIDE(desc_head);
  assign h_sram_pstride = DMA_SRAM_PLANE_STRIDE(desc_head);
  assign h_bank = DMA_BANK(desc_head);
  assign h_chan = DMA_CHAN(desc_head);

  logic g_active;
  logic [31:0] k_line_bytes, k_lines, k_planes, k_ddr_stride, k_sram_stride, k_ddr_pstride, k_sram_pstride, k_bank, k_chan;
  logic [31:0] g_beat, g_line, g_plane, g_addr, g_line_addr, g_plane_addr;
  logic [8:0] g_line_base, g_plane_base;
  logic [4:0] g_burst_left;
  logic [4:0] g_len;
  logic [8:0] g_to_boundary;
  logic [31:0] g_rem_beats;
  logic g_last_in_line, g_last_line, g_last_plane, g_last;
  logic rd_v;
  logic [DW-129:0] rd_meta;

  always_comb begin
    g_rem_beats = {4'd0, k_line_bytes[31:4]} - g_beat;
    g_to_boundary = 9'd256 - {1'b0, g_addr[7:0]};
    g_len = 5'd16;
    if (g_rem_beats < 32'd16) g_len = g_rem_beats[4:0];
    if (g_to_boundary[8:4] < g_len) g_len = g_to_boundary[8:4];
    g_last_in_line = g_beat + 32'd1 == {4'd0, k_line_bytes[31:4]};
    g_last_line = g_line + 32'd1 == k_lines;
    g_last_plane = g_plane + 32'd1 == k_planes;
    g_last = g_last_in_line && g_last_line && g_last_plane;
  end

  wire g_step = g_active && ({1'b0, dq_count} + 5'(rd_v) < 5'(DATA_DEPTH - 1));
  assign o_rd_en = g_step;
  assign o_rd_bank = k_bank[0];
  assign o_rd_addr = g_line_base + g_beat[8:0];
  assign desc_pop = g_step && g_last;

  always_ff @(posedge clk) begin
    if (rst) begin
      g_active <= 1'b0;
      rd_v <= 1'b0;
    end else begin
      rd_v <= g_step;
      if (g_step) begin
        rd_meta <= {g_burst_left == 5'd0, (g_burst_left == 5'd0) ? g_len : 5'd0, g_addr, g_last, k_chan[3:0]};
        g_burst_left <= ((g_burst_left == 5'd0) ? g_len : g_burst_left) - 5'd1;
        g_addr <= g_addr + 32'd16;
        g_beat <= g_beat + 32'd1;
        if (g_last_in_line) begin
          g_beat <= '0;
          if (g_last_line) begin
            g_line <= '0;
            g_plane <= g_plane + 32'd1;
            g_plane_addr <= g_plane_addr + k_ddr_pstride;
            g_line_addr <= g_plane_addr + k_ddr_pstride;
            g_addr <= g_plane_addr + k_ddr_pstride;
            g_plane_base <= g_plane_base + k_sram_pstride[12:4];
            g_line_base <= g_plane_base + k_sram_pstride[12:4];
            g_burst_left <= '0;
          end else begin
            g_line <= g_line + 32'd1;
            g_line_addr <= g_line_addr + k_ddr_stride;
            g_addr <= g_line_addr + k_ddr_stride;
            g_line_base <= g_line_base + k_sram_stride[12:4];
            g_burst_left <= '0;
          end
        end
        if (g_last) g_active <= 1'b0;
      end else if (!g_active && !desc_empty) begin
        g_active <= 1'b1;
        k_line_bytes <= h_line_bytes;
        k_lines <= h_lines;
        k_planes <= h_planes;
        k_ddr_stride <= h_ddr_stride;
        k_sram_stride <= h_sram_stride;
        k_ddr_pstride <= h_ddr_pstride;
        k_sram_pstride <= h_sram_pstride;
        k_bank <= h_bank;
        k_chan <= h_chan;
        g_beat <= '0;
        g_line <= '0;
        g_plane <= '0;
        g_addr <= h_ddr;
        g_line_addr <= h_ddr;
        g_plane_addr <= h_ddr;
        g_line_base <= h_sram[12:4];
        g_plane_base <= h_sram[12:4];
        g_burst_left <= '0;
      end
    end
  end

  assign dq_push = rd_v;
  assign dq_push_data = {o_rd_data, rd_meta};

  wire [4:0] hd_len = dq_head[41:37];
  wire [31:0] hd_addr = dq_head[36:5];
  wire hd_last = dq_head[4];
  wire [3:0] hd_chan = dq_head[3:0];

  logic in_burst;
  logic [31:0] b_addr;
  logic [4:0] b_len, b_left;
  logic [15:0] desc_bursts;
  logic [15:0] resp_avail;

  assign m_write = !dq_empty && !ret_full;
  assign m_writedata = dq_head[DW-1 -: 128];
  assign m_address = in_burst ? b_addr : hd_addr;
  assign m_burstcount = in_burst ? b_len : hd_len;
  assign m_byteenable = 16'hffff;
  assign dq_pop = m_write && !m_waitrequest;
  assign beat_out = dq_pop;

  wire beat_last_of_burst = in_burst ? (b_left == 5'd1) : (hd_len == 5'd1);
  assign ret_push = dq_pop && beat_last_of_burst && hd_last;
  assign ret_push_data = {hd_chan, desc_bursts + 16'd1};

  wire [15:0] resp_now = resp_avail + 16'(m_writeresponsevalid);
  assign ret_pop = !ret_empty && (resp_now >= ret_head[15:0]);

  always_ff @(posedge clk) begin
    if (rst) begin
      in_burst <= 1'b0;
      desc_bursts <= '0;
      resp_avail <= '0;
      st_done <= 1'b0;
    end else begin
      st_done <= ret_pop;
      st_done_chan <= ret_head[19:16];
      resp_avail <= resp_now - (ret_pop ? ret_head[15:0] : 16'd0);
      if (dq_pop) begin
        if (!in_burst) begin
          b_addr <= hd_addr;
          b_len <= hd_len;
          b_left <= hd_len - 5'd1;
          in_burst <= hd_len != 5'd1;
        end else begin
          b_left <= b_left - 5'd1;
          if (b_left == 5'd1) in_burst <= 1'b0;
        end
        if (beat_last_of_burst) desc_bursts <= hd_last ? 16'd0 : desc_bursts + 16'd1;
      end
    end
  end

endmodule
