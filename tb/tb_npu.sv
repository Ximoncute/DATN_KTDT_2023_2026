`timescale 1ns/1ps
module tb_npu;
  import npu_isa_pkg::*;
  `include "tb_params.svh"

  localparam int RD_LAT = 24;
  localparam int WR_LAT = 16;
  localparam int MAX_RD = 32;
  localparam int QD = 64;
  localparam int OUT_LINES = (P_OUT_BYTES + 15) / 16;

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #5 clk = ~clk;

  logic [4:0] s_address = '0;
  logic s_read = 1'b0;
  logic s_write = 1'b0;
  logic [31:0] s_writedata = '0;
  logic [31:0] s_readdata;
  logic irq;
  logic [31:0] rm_address;
  logic rm_read;
  logic [4:0] rm_burstcount;
  logic rm_waitrequest = 1'b0;
  logic [127:0] rm_readdata = '0;
  logic rm_readdatavalid = 1'b0;
  logic [31:0] wm_address;
  logic wm_write;
  logic [4:0] wm_burstcount;
  logic [127:0] wm_writedata;
  logic [15:0] wm_byteenable;
  logic wm_waitrequest = 1'b0;
  logic wm_writeresponsevalid = 1'b0;
  logic [1:0] wm_response = 2'b00;

  npu_top dut (.*);

  logic [127:0] mem [0:P_WORDS-1];
  logic [127:0] expect_mem [0:OUT_LINES-1];

  logic [31:0] rq_addr [0:QD-1];
  int rq_beats [0:QD-1];
  longint rq_ready [0:QD-1];
  int rq_head = 0, rq_tail = 0, rq_n = 0, rbeat = 0;
  longint wq_ready [0:QD-1];
  int wq_head = 0, wq_tail = 0, wq_n = 0;
  longint now = 0;
  bit in_burst = 0;
  logic [31:0] w_addr;
  int w_len = 0, w_idx = 0;
  int bus_errors = 0;
  int rd_beats_total = 0, wr_beats_total = 0;

  function automatic int line_of(input logic [31:0] a);
    return int'((a - P_BASE) >> 4);
  endfunction

  always begin
    @(negedge clk);
    rm_waitrequest = (rq_n >= MAX_RD);
    wm_waitrequest = 1'b0;
    rm_readdatavalid = 1'b0;
    if (rq_n > 0 && rq_ready[rq_head] <= now) begin
      rm_readdata = mem[line_of(rq_addr[rq_head]) + rbeat];
      rm_readdatavalid = 1'b1;
      rd_beats_total++;
      rbeat++;
      if (rbeat == rq_beats[rq_head]) begin
        rbeat = 0;
        rq_head = (rq_head + 1) % QD;
        rq_n--;
      end
    end
    wm_writeresponsevalid = 1'b0;
    wm_response = 2'b00;
    if (wq_n > 0 && wq_ready[wq_head] <= now) begin
      wm_writeresponsevalid = 1'b1;
      wq_head = (wq_head + 1) % QD;
      wq_n--;
    end
    #1;
    if (!rst && rm_read && !rm_waitrequest) begin
      if (rm_burstcount == 0 || rm_burstcount > DMA_MAX_BURST || rm_address[3:0] != 0 || line_of(rm_address) + rm_burstcount > P_WORDS) bus_errors++;
      rq_addr[rq_tail] = rm_address;
      rq_beats[rq_tail] = rm_burstcount;
      rq_ready[rq_tail] = now + RD_LAT;
      rq_tail = (rq_tail + 1) % QD;
      rq_n++;
    end
    if (!rst && wm_write && !wm_waitrequest) begin
      if (!in_burst) begin
        w_addr = wm_address;
        w_len = wm_burstcount;
        w_idx = 0;
        in_burst = 1;
        if (w_len == 0 || w_len > DMA_MAX_BURST || w_addr[3:0] != 0 || line_of(w_addr) + w_len > P_WORDS) bus_errors++;
      end else if (wm_address != w_addr || wm_burstcount != w_len) begin
        bus_errors++;
      end
      for (int b = 0; b < 16; b++)
        if (wm_byteenable[b]) mem[line_of(w_addr) + w_idx][8*b +: 8] = wm_writedata[8*b +: 8];
      wr_beats_total++;
      w_idx++;
      if (w_idx == w_len) begin
        in_burst = 0;
        wq_ready[wq_tail] = now + WR_LAT;
        wq_tail = (wq_tail + 1) % QD;
        wq_n++;
      end
    end
    now++;
  end

  task automatic csr_write(input logic [7:0] a, input logic [31:0] v);
    @(negedge clk);
    s_address = a[6:2];
    s_write = 1'b1;
    s_writedata = v;
    @(negedge clk);
    s_write = 1'b0;
  endtask

  task automatic csr_read(input logic [7:0] a, output logic [31:0] v);
    @(negedge clk);
    s_address = a[6:2];
    s_read = 1'b1;
    @(negedge clk);
    s_read = 1'b0;
    @(negedge clk);
    v = s_readdata;
  endtask

  initial begin
    logic [31:0] v, lo, hi;
    longint t0, t1;
    int bad, polls;
    $readmemh("mem.hex", mem);
    $readmemh("expect.hex", expect_mem);
    repeat (8) @(negedge clk);
    rst = 1'b0;
    csr_read(CSR_ID, v);
    if (v != NPU_ID) begin
      $display("tb_npu FAIL: CSR_ID = %h, expected %h", v, NPU_ID);
      $finish;
    end
    csr_write(CSR_PROG_BASE, P_PROG);
    csr_write(CSR_PROG_COUNT, P_COUNT);
    t0 = now;
    csr_write(CSR_CTRL, CTRL_START);
    polls = 0;
    do begin
      csr_read(CSR_STATUS, v);
      polls++;
    end while (((v & STATUS_DONE) == 0 || (v & STATUS_BUSY) != 0) && polls < 200000);
    t1 = now;
    if ((v & STATUS_ERROR) != 0 || polls >= 200000) begin
      csr_read(CSR_PC, lo);
      csr_read(CSR_ERR_CODE, hi);
      $display("tb_npu FAIL: status %h pc %0d err %0d polls %0d", v, lo, hi, polls);
      $finish;
    end
    csr_read(CSR_CYCLES_LO, lo);
    csr_read(CSR_CYCLES_HI, hi);
    bad = 0;
    for (int i = 0; i < P_OUT_BYTES; i++)
      if (mem[line_of(P_OUT) + i / 16][8*(i%16) +: 8] !== expect_mem[i / 16][8*(i%16) +: 8]) bad++;
    $display("tb_npu: program %0d instructions at %h, NPU cycle counter %0d, testbench clocks from START to DONE seen %0d", P_COUNT, P_PROG, {hi, lo}, t1 - t0);
    $display("tb_npu: read beats %0d, write beats %0d, bus protocol errors %0d", rd_beats_total, wr_beats_total, bus_errors);
    $display("tb_npu: output %0d bytes at %h, bytes differing from golden %0d", P_OUT_BYTES, P_OUT, bad);
    if (bad == 0 && bus_errors == 0) $display("tb_npu PASS");
    else $display("tb_npu FAIL");
    $finish;
  end
endmodule
