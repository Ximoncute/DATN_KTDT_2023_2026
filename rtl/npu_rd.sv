module npu_rd #(
  parameter int FETCH_DEPTH = 4,
  parameter int TAG_DEPTH = 16,
  parameter int DESC_DEPTH = 4
) (
  input  logic          clk,
  input  logic          rst,

  input  logic          fetch_start,
  input  logic [31:0]   prog_base,
  input  logic [31:0]   prog_count,
  output logic          ins_valid,
  output logic [511:0]  ins_data,
  input  logic          ins_pop,

  input  logic          ld_push,
  input  logic [511:0]  ld_ins,
  output logic          ld_full,
  output logic          ld_done,
  output logic [3:0]    ld_done_chan,

  output logic          sram_wr_en,
  output logic [3:0]    sram_wr_mem,
  output logic          sram_wr_bank,
  output logic [11:0]   sram_wr_line,
  output logic [127:0]  sram_wr_data,

  output logic [31:0]   m_address,
  output logic          m_read,
  output logic [4:0]    m_burstcount,
  input  logic          m_waitrequest,
  input  logic [127:0]  m_readdata,
  input  logic          m_readdatavalid,

  output logic          beat_in
);
  import npu_isa_pkg::*;

  logic [511:0] desc_head;
  logic desc_empty, desc_full, desc_pop;
  logic [$clog2(DESC_DEPTH):0] desc_count;
  npu_fifo #(.WIDTH(512), .DEPTH(DESC_DEPTH)) u_desc (
    .clk(clk), .rst(rst), .push(ld_push), .push_data(ld_ins), .pop(desc_pop),
    .head(desc_head), .empty(desc_empty), .full(desc_full), .count(desc_count));
  assign ld_full = desc_full;

  logic [511:0] resp_head, resp_q_head;
  logic resp_empty, resp_full, resp_push, resp_pop, resp_q_pop, resp_out_v;
  logic [$clog2(DESC_DEPTH):0] resp_count;
  npu_fifo #(.WIDTH(512), .DEPTH(DESC_DEPTH)) u_resp (
    .clk(clk), .rst(rst), .push(resp_push), .push_data(desc_head), .pop(resp_q_pop),
    .head(resp_q_head), .empty(resp_empty), .full(resp_full), .count(resp_count));
  assign resp_q_pop = !resp_empty && (!resp_out_v || resp_pop);
  always_ff @(posedge clk) begin
    if (rst) resp_out_v <= 1'b0;
    else if (resp_q_pop) resp_out_v <= 1'b1;
    else if (resp_pop) resp_out_v <= 1'b0;
    if (resp_q_pop) resp_head <= resp_q_head;
  end

  logic [5:0] tag_head;
  logic tag_empty, tag_full, tag_push, tag_pop;
  logic [5:0] tag_push_data;
  logic [$clog2(TAG_DEPTH):0] tag_count;
  npu_fifo #(.WIDTH(6), .DEPTH(TAG_DEPTH)) u_tag (
    .clk(clk), .rst(rst), .push(tag_push), .push_data(tag_push_data), .pop(tag_pop),
    .head(tag_head), .empty(tag_empty), .full(tag_full), .count(tag_count));

  logic [511:0] ins_q_head;
  logic ins_q_empty, ins_q_full, ins_q_push;
  logic [$clog2(FETCH_DEPTH):0] ins_q_count;
  logic [511:0] ins_asm;
  logic ins_q_pop, ins_out_v;
  logic [511:0] ins_out_d;
  npu_fifo #(.WIDTH(512), .DEPTH(FETCH_DEPTH)) u_ins (
    .clk(clk), .rst(rst), .push(ins_q_push), .push_data({m_readdata, ins_asm[383:0]}), .pop(ins_q_pop),
    .head(ins_q_head), .empty(ins_q_empty), .full(ins_q_full), .count(ins_q_count));
  assign ins_q_pop = !ins_q_empty && (!ins_out_v || ins_pop);
  always_ff @(posedge clk) begin
    if (rst) ins_out_v <= 1'b0;
    else if (ins_q_pop) ins_out_v <= 1'b1;
    else if (ins_pop) ins_out_v <= 1'b0;
    if (ins_q_pop) ins_out_d <= ins_q_head;
  end
  assign ins_valid = ins_out_v;
  assign ins_data = ins_out_d;

  logic [31:0] f_idx, f_count, f_addr;
  logic [3:0] f_inflight;
  logic fetch_want;

  logic q_active;
  logic [31:0] q_addr, q_line_addr, q_plane_addr, q_rem, q_line_bytes, q_lines, q_planes, q_line, q_plane, q_ddr_stride, q_ddr_pstride;
  logic [4:0] q_burst;
  logic [8:0] q_to_boundary;
  logic dma_want;

  logic [31:0] d_ddr, d_line_bytes, d_lines, d_ddr_stride, d_planes, d_ddr_pstride;

  assign d_ddr = DMA_DDR_ADDR(desc_head);
  assign d_line_bytes = DMA_LINE_BYTES(desc_head);
  assign d_lines = DMA_LINES(desc_head);
  assign d_ddr_stride = DMA_DDR_STRIDE(desc_head);
  assign d_planes = DMA_PLANES(desc_head);
  assign d_ddr_pstride = DMA_DDR_PLANE_STRIDE(desc_head);

  always_comb begin
    q_to_boundary = 9'd256 - {1'b0, q_addr[7:0]};
    q_burst = 5'd16;
    if (q_rem[31:4] < 28'd16) q_burst = q_rem[8:4];
    if (q_to_boundary[8:4] < q_burst) q_burst = q_to_boundary[8:4];
  end

  assign fetch_want = (f_idx < f_count) && ({1'b0, ins_q_count} + {1'b0, f_inflight} < 5'(FETCH_DEPTH));
  assign dma_want = q_active;

  logic issue_fetch, issue_dma;
  always_comb begin
    issue_fetch = 1'b0;
    issue_dma = 1'b0;
    if (!m_read || !m_waitrequest) begin
      if (tag_count < ($clog2(TAG_DEPTH)+1)'(TAG_DEPTH - 1)) begin
        if (fetch_want) issue_fetch = 1'b1;
        else if (dma_want) issue_dma = 1'b1;
      end
    end
  end

  assign tag_push = m_read && !m_waitrequest;

  always_ff @(posedge clk) begin
    if (rst) begin
      m_read <= 1'b0;
      f_idx <= '0;
      f_count <= '0;
      f_inflight <= '0;
      q_active <= 1'b0;
      tag_push_data <= '0;
    end else begin
      if (fetch_start) begin
        f_idx <= '0;
        f_count <= prog_count;
        f_addr <= prog_base;
      end
      if (m_read && !m_waitrequest) m_read <= 1'b0;
      if (issue_fetch) begin
        m_read <= 1'b1;
        m_address <= f_addr;
        m_burstcount <= 5'd4;
        tag_push_data <= {1'b1, 5'd4};
        f_addr <= f_addr + 32'd64;
        f_idx <= f_idx + 32'd1;
      end else if (issue_dma) begin
        m_read <= 1'b1;
        m_address <= q_addr;
        m_burstcount <= q_burst;
        tag_push_data <= {1'b0, q_burst};
        if (q_rem == {23'd0, q_burst, 4'd0}) begin
          if (q_line + 32'd1 == q_lines) begin
            if (q_plane + 32'd1 == q_planes) begin
              q_active <= 1'b0;
            end else begin
              q_plane <= q_plane + 32'd1;
              q_line <= '0;
              q_plane_addr <= q_plane_addr + q_ddr_pstride;
              q_line_addr <= q_plane_addr + q_ddr_pstride;
              q_addr <= q_plane_addr + q_ddr_pstride;
              q_rem <= q_line_bytes;
            end
          end else begin
            q_line <= q_line + 32'd1;
            q_line_addr <= q_line_addr + q_ddr_stride;
            q_addr <= q_line_addr + q_ddr_stride;
            q_rem <= q_line_bytes;
          end
        end else begin
          q_addr <= q_addr + {23'd0, q_burst, 4'd0};
          q_rem <= q_rem - {23'd0, q_burst, 4'd0};
        end
      end
      f_inflight <= f_inflight + 4'(issue_fetch) - 4'(ins_q_push);
      if (desc_pop) begin
        q_active <= 1'b1;
        q_addr <= d_ddr;
        q_line_addr <= d_ddr;
        q_plane_addr <= d_ddr;
        q_rem <= d_line_bytes;
        q_line_bytes <= d_line_bytes;
        q_lines <= d_lines;
        q_planes <= d_planes;
        q_ddr_stride <= d_ddr_stride;
        q_ddr_pstride <= d_ddr_pstride;
        q_line <= '0;
        q_plane <= '0;
      end
    end
  end

  assign desc_pop = !q_active && !desc_empty && !resp_full;
  assign resp_push = desc_pop;

  logic [4:0] t_beats;
  logic [1:0] f_beat;

  logic r_active;
  logic [11:0] r_line_base, r_plane_base;
  logic [31:0] r_beat, r_line, r_plane;
  logic [31:0] rh_sram, rh_line_bytes, rh_lines, rh_sram_stride, rh_planes, rh_sram_pstride, rh_mem, rh_bank, rh_chan;
  logic [11:0] c_line_base, c_plane_base;
  logic [31:0] c_beat, c_line, c_plane;

  assign rh_sram = DMA_SRAM_OFF(resp_head);
  assign rh_line_bytes = DMA_LINE_BYTES(resp_head);
  assign rh_lines = DMA_LINES(resp_head);
  assign rh_sram_stride = DMA_SRAM_STRIDE(resp_head);
  assign rh_planes = DMA_PLANES(resp_head);
  assign rh_sram_pstride = DMA_SRAM_PLANE_STRIDE(resp_head);
  assign rh_mem = DMA_MEM(resp_head);
  assign rh_bank = DMA_BANK(resp_head);
  assign rh_chan = DMA_CHAN(resp_head);

  always_comb begin
    if (r_active) begin
      c_line_base = r_line_base;
      c_plane_base = r_plane_base;
      c_beat = r_beat;
      c_line = r_line;
      c_plane = r_plane;
    end else begin
      c_line_base = rh_sram[15:4];
      c_plane_base = rh_sram[15:4];
      c_beat = '0;
      c_line = '0;
      c_plane = '0;
    end
  end

  wire dma_beat = m_readdatavalid && !tag_head[5];
  wire fetch_beat = m_readdatavalid && tag_head[5];
  wire last_in_line = (c_beat + 32'd1) == {4'd0, rh_line_bytes[31:4]};
  wire last_line = (c_line + 32'd1) == rh_lines;
  wire last_plane = (c_plane + 32'd1) == rh_planes;
  wire desc_last_beat = dma_beat && last_in_line && last_line && last_plane;

  assign tag_pop = m_readdatavalid && (t_beats + 5'd1 == tag_head[4:0]);
  assign ins_q_push = fetch_beat && (f_beat == 2'd3);
  assign resp_pop = desc_last_beat;
  assign beat_in = dma_beat;

  always_ff @(posedge clk) begin
    if (rst) begin
      t_beats <= '0;
      f_beat <= '0;
      r_active <= 1'b0;
      sram_wr_en <= 1'b0;
      ld_done <= 1'b0;
    end else begin
      sram_wr_en <= dma_beat;
      ld_done <= desc_last_beat;
      if (m_readdatavalid) t_beats <= tag_pop ? 5'd0 : t_beats + 5'd1;
      if (fetch_beat) begin
        f_beat <= f_beat + 2'd1;
        ins_asm[f_beat*128 +: 128] <= m_readdata;
      end
      if (dma_beat) begin
        sram_wr_line <= c_line_base + c_beat[11:0];
        sram_wr_mem <= rh_mem[3:0];
        sram_wr_bank <= rh_bank[0];
        sram_wr_data <= m_readdata;
        ld_done_chan <= rh_chan[3:0];
        if (desc_last_beat) begin
          r_active <= 1'b0;
        end else begin
          r_active <= 1'b1;
          r_line_base <= c_line_base;
          r_plane_base <= c_plane_base;
          r_beat <= c_beat + 32'd1;
          r_line <= c_line;
          r_plane <= c_plane;
          if (last_in_line) begin
            r_beat <= '0;
            if (last_line) begin
              r_line <= '0;
              r_plane <= c_plane + 32'd1;
              r_plane_base <= c_plane_base + rh_sram_pstride[15:4];
              r_line_base <= c_plane_base + rh_sram_pstride[15:4];
            end else begin
              r_line <= c_line + 32'd1;
              r_line_base <= c_line_base + rh_sram_stride[15:4];
            end
          end
        end
      end
    end
  end
endmodule
