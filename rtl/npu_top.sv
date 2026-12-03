module npu_top (
  input  logic          clk,
  input  logic          rst,

  input  logic [4:0]    s_address,
  input  logic          s_read,
  input  logic          s_write,
  input  logic [31:0]   s_writedata,
  output logic [31:0]   s_readdata,
  output logic          irq,

  output logic [31:0]   rm_address,
  output logic          rm_read,
  output logic [4:0]    rm_burstcount,
  input  logic          rm_waitrequest,
  input  logic [127:0]  rm_readdata,
  input  logic          rm_readdatavalid,

  output logic [31:0]   wm_address,
  output logic          wm_write,
  output logic [4:0]    wm_burstcount,
  output logic [127:0]  wm_writedata,
  output logic [15:0]   wm_byteenable,
  input  logic          wm_waitrequest,
  input  logic          wm_writeresponsevalid,
  input  logic [1:0]    wm_response
);
  import npu_isa_pkg::*;

  localparam int N = 16;
  localparam int A_AW = $clog2(A_BANK_BYTES / 16);
  localparam int W_AW = $clog2(W_BANK_BYTES / 16);
  localparam int P_AW = $clog2(P_BANK_BYTES / 16);
  localparam int O_AW = $clog2(O_BANK_BYTES / 16);
  localparam int ACC_AW = $clog2(ACC_DEPTH);

  typedef enum logic [2:0] {S_IDLE, S_START, S_RUN, S_HALT, S_ERR} seq_t;
  seq_t seq;

  logic core_rst;
  logic fetch_start;
  logic [31:0] prog_base, prog_count, trace_base;
  logic irq_en, done_flag, err_flag, halted_flag;
  logic [31:0] pc, err_code;
  logic bus_err;
  logic [63:0] cnt_cycles;
  logic [31:0] cnt_mac, cnt_rd_bytes, cnt_wr_bytes, cnt_stall_dma, cnt_ppu, cnt_stall_ppu;
  logic [5:0] chan_cnt [8];
  logic push_q;
  logic [3:0] push_chan_q;
  logic [7:0] chan_busy;

  logic ins_valid, ins_pop;
  logic [511:0] ins;
  logic [7:0] opc;

  logic ld_push, ld_full, ld_done, ld_done_d;
  logic [3:0] ld_done_chan, ld_done_chan_d;
  logic st_push, st_full, st_done;
  logic [3:0] st_done_chan;
  logic dmaw_en, dmaw_bank;
  logic [3:0] dmaw_mem;
  logic [11:0] dmaw_line;
  logic [127:0] dmaw_data;
  logic beat_in, beat_out;

  logic c_start, c_done, c_active, c_acc_bank, c_mac_busy;
  logic c_a_rd_en, c_a_rd_bank;
  logic [A_AW-1:0] c_a_rd_addr;
  logic c_w_rd_en, c_w_rd_bank;
  logic [W_AW-1:0] c_w_rd_addr;
  logic c_acc_rd_en, c_acc_wr_en;
  logic [ACC_AW-1:0] c_acc_rd_addr, c_acc_wr_addr;
  logic [N*32-1:0] c_acc_wr_data;
  logic fin_req, fin_o_bank, fin_use_lut, fin_p_bank, fin_ack;
  logic [O_AW-1:0] fin_o_line;
  logic [ACC_AW:0] fin_pixels;
  logic [7:0] fin_out_zp, fin_act_min, fin_act_max;
  logic [P_AW-1:0] fin_p_line;

  logic elt_req, elt_ack, ppu_busy;
  logic p_p_rd_en, p_p_rd_bank;
  logic [P_AW-1:0] p_p_rd_addr;
  logic p_acc_rd_en, p_acc_rd_bank, p_acc_wr_en, p_acc_wr_bank;
  logic [ACC_AW-1:0] p_acc_rd_addr, p_acc_wr_addr;
  logic [N*32-1:0] p_acc_wr_data;
  logic p_a_rd_en, p_a_rd_bank;
  logic [A_AW-1:0] p_a_rd_addr;
  logic p_o_wr_en, p_o_wr_bank;
  logic [O_AW-1:0] p_o_wr_addr;
  logic [127:0] p_o_wr_data;
  logic o_rd_en, o_rd_bank;
  logic [8:0] o_rd_addr;

  logic [127:0] a_q [2], w_q [2], p_q [2], o_q [2];
  logic [N*32-1:0] acc_q [2];
  logic p_a_sel_q, p_p_sel_q, o_sel_q;

  logic [31:0] d_mem, d_bank, d_chan, d_ddr, d_sram, d_line, d_dstr, d_sstr, d_dps, d_sps;
  logic dma_ok;
  logic wait_ok, wait_ppu_block, all_idle;
  logic [31:0] wait_mask;
  logic exec_started;

  npu_rd u_rd (
    .clk(clk), .rst(core_rst), .fetch_start(fetch_start), .prog_base(prog_base), .prog_count(prog_count),
    .ins_valid(ins_valid), .ins_data(ins), .ins_pop(ins_pop),
    .ld_push(ld_push), .ld_ins(ins), .ld_full(ld_full), .ld_done(ld_done), .ld_done_chan(ld_done_chan),
    .sram_wr_en(dmaw_en), .sram_wr_mem(dmaw_mem), .sram_wr_bank(dmaw_bank), .sram_wr_line(dmaw_line), .sram_wr_data(dmaw_data),
    .m_address(rm_address), .m_read(rm_read), .m_burstcount(rm_burstcount), .m_waitrequest(rm_waitrequest),
    .m_readdata(rm_readdata), .m_readdatavalid(rm_readdatavalid), .beat_in(beat_in));

  npu_wr u_wr (
    .clk(clk), .rst(core_rst), .st_push(st_push), .st_ins(ins), .st_full(st_full), .st_done(st_done), .st_done_chan(st_done_chan),
    .o_rd_en(o_rd_en), .o_rd_bank(o_rd_bank), .o_rd_addr(o_rd_addr), .o_rd_data(o_sel_q ? o_q[1] : o_q[0]),
    .m_address(wm_address), .m_write(wm_write), .m_burstcount(wm_burstcount), .m_writedata(wm_writedata),
    .m_byteenable(wm_byteenable), .m_waitrequest(wm_waitrequest), .m_writeresponsevalid(wm_writeresponsevalid), .beat_out(beat_out));

  npu_compute #(.N(N), .ACC_AW(ACC_AW), .A_AW(A_AW), .W_AW(W_AW), .P_AW(P_AW), .O_AW(O_AW)) u_compute (
    .clk(clk), .rst(core_rst), .start(c_start), .ins(ins), .done(c_done), .active(c_active), .acc_bank_sel(c_acc_bank),
    .mac_busy(c_mac_busy),
    .a_rd_en(c_a_rd_en), .a_rd_bank(c_a_rd_bank), .a_rd_addr(c_a_rd_addr), .a_rd_data(c_a_rd_bank ? a_q[1] : a_q[0]),
    .w_rd_en(c_w_rd_en), .w_rd_bank(c_w_rd_bank), .w_rd_addr(c_w_rd_addr), .w_rd_data(c_w_rd_bank ? w_q[1] : w_q[0]),
    .acc_rd_en(c_acc_rd_en), .acc_rd_addr(c_acc_rd_addr), .acc_rd_data(c_acc_bank ? acc_q[1] : acc_q[0]),
    .acc_wr_en(c_acc_wr_en), .acc_wr_addr(c_acc_wr_addr), .acc_wr_data(c_acc_wr_data),
    .fin_req(fin_req), .fin_o_bank(fin_o_bank), .fin_o_line(fin_o_line), .fin_pixels(fin_pixels), .fin_out_zp(fin_out_zp),
    .fin_act_min(fin_act_min), .fin_act_max(fin_act_max), .fin_use_lut(fin_use_lut), .fin_p_bank(fin_p_bank),
    .fin_p_line(fin_p_line), .fin_ack(fin_ack));

  npu_ppu #(.N(N), .LANES(PPU_LANES), .ACC_AW(ACC_AW), .A_AW(A_AW), .P_AW(P_AW), .O_AW(O_AW)) u_ppu (
    .clk(clk), .rst(core_rst),
    .fin_req(fin_req), .fin_acc_bank(c_acc_bank), .fin_o_bank(fin_o_bank), .fin_o_line(fin_o_line), .fin_pixels(fin_pixels),
    .fin_out_zp(fin_out_zp), .fin_act_min(fin_act_min), .fin_act_max(fin_act_max), .fin_use_lut(fin_use_lut),
    .fin_p_bank(fin_p_bank), .fin_p_line(fin_p_line), .fin_ack(fin_ack),
    .elt_req(elt_req), .elt_ins(ins), .elt_ack(elt_ack), .busy(ppu_busy),
    .p_rd_en(p_p_rd_en), .p_rd_bank(p_p_rd_bank), .p_rd_addr(p_p_rd_addr), .p_rd_data(p_p_sel_q ? p_q[1] : p_q[0]),
    .acc_rd_en(p_acc_rd_en), .acc_rd_bank(p_acc_rd_bank), .acc_rd_addr(p_acc_rd_addr), .acc_rd_data(p_acc_rd_bank ? acc_q[1] : acc_q[0]),
    .acc_wr_en(p_acc_wr_en), .acc_wr_bank(p_acc_wr_bank), .acc_wr_addr(p_acc_wr_addr), .acc_wr_data(p_acc_wr_data),
    .a_rd_en(p_a_rd_en), .a_rd_bank(p_a_rd_bank), .a_rd_addr(p_a_rd_addr), .a_rd_data(p_a_sel_q ? a_q[1] : a_q[0]),
    .o_wr_en(p_o_wr_en), .o_wr_bank(p_o_wr_bank), .o_wr_addr(p_o_wr_addr), .o_wr_data(p_o_wr_data),
    .lut_wr_en(dmaw_en && dmaw_mem == MEM_LUT[3:0]), .lut_wr_line(dmaw_line[3:0]), .lut_wr_data(dmaw_data));

  always_ff @(posedge clk) begin
    if (core_rst) begin
      ld_done_d <= 1'b0;
      push_q <= 1'b0;
    end else begin
      ld_done_d <= ld_done;
      push_q <= ld_push || st_push;
    end
    push_chan_q <= d_chan[3:0];
    ld_done_chan_d <= ld_done_chan;
    if (p_a_rd_en) p_a_sel_q <= p_a_rd_bank;
    if (p_p_rd_en) p_p_sel_q <= p_p_rd_bank;
    if (o_rd_en) o_sel_q <= o_rd_bank;
  end

  genvar gb;
  generate
    for (gb = 0; gb < 2; gb++) begin : g_bank
      logic a_use_ppu, acc_use_c;
      logic a_we, w_we, p_we;
      logic [A_AW-1:0] a_wa;
      logic [W_AW-1:0] w_wa;
      logic [P_AW-1:0] p_wa;
      logic [127:0] a_wd, w_wd, p_wd;
      always_ff @(posedge clk) begin
        if (core_rst) begin
          a_we <= 1'b0;
          w_we <= 1'b0;
          p_we <= 1'b0;
        end else begin
          a_we <= dmaw_en && dmaw_mem == MEM_A[3:0] && dmaw_bank == gb;
          w_we <= dmaw_en && dmaw_mem == MEM_W[3:0] && dmaw_bank == gb;
          p_we <= dmaw_en && dmaw_mem == MEM_P[3:0] && dmaw_bank == gb;
        end
        if (dmaw_en && dmaw_mem == MEM_A[3:0] && dmaw_bank == gb) begin
          a_wa <= dmaw_line[A_AW-1:0];
          a_wd <= dmaw_data;
        end
        if (dmaw_en && dmaw_mem == MEM_W[3:0] && dmaw_bank == gb) begin
          w_wa <= dmaw_line[W_AW-1:0];
          w_wd <= dmaw_data;
        end
        if (dmaw_en && dmaw_mem == MEM_P[3:0] && dmaw_bank == gb) begin
          p_wa <= dmaw_line[P_AW-1:0];
          p_wd <= dmaw_data;
        end
      end
      assign a_use_ppu = p_a_rd_en && (p_a_rd_bank == gb);
      assign acc_use_c = c_active && (c_acc_bank == gb);

      npu_ram_sdp #(.WIDTH(128), .DEPTH(A_BANK_BYTES / 16)) u_a (
        .clk(clk),
        .wr_en(a_we), .wr_addr(a_wa), .wr_data(a_wd),
        .rd_en(a_use_ppu || (c_a_rd_en && c_a_rd_bank == gb)), .rd_addr(a_use_ppu ? p_a_rd_addr : c_a_rd_addr), .rd_data(a_q[gb]));

      npu_ram_sdp #(.WIDTH(128), .DEPTH(W_BANK_BYTES / 16)) u_w (
        .clk(clk),
        .wr_en(w_we), .wr_addr(w_wa), .wr_data(w_wd),
        .rd_en(c_w_rd_en && c_w_rd_bank == gb), .rd_addr(c_w_rd_addr), .rd_data(w_q[gb]));

      npu_ram_sdp #(.WIDTH(128), .DEPTH(P_BANK_BYTES / 16)) u_p (
        .clk(clk),
        .wr_en(p_we), .wr_addr(p_wa), .wr_data(p_wd),
        .rd_en(p_p_rd_en && p_p_rd_bank == gb), .rd_addr(p_p_rd_addr), .rd_data(p_q[gb]));

      npu_ram_sdp #(.WIDTH(128), .DEPTH(O_BANK_BYTES / 16)) u_o (
        .clk(clk),
        .wr_en(p_o_wr_en && p_o_wr_bank == gb), .wr_addr(p_o_wr_addr), .wr_data(p_o_wr_data),
        .rd_en(o_rd_en && o_rd_bank == gb), .rd_addr(o_rd_addr[O_AW-1:0]), .rd_data(o_q[gb]));

      npu_ram_sdp #(.WIDTH(N*32), .DEPTH(ACC_DEPTH)) u_acc (
        .clk(clk),
        .wr_en(acc_use_c ? c_acc_wr_en : (p_acc_wr_en && p_acc_wr_bank == gb)),
        .wr_addr(acc_use_c ? c_acc_wr_addr : p_acc_wr_addr),
        .wr_data(acc_use_c ? c_acc_wr_data : p_acc_wr_data),
        .rd_en(acc_use_c ? c_acc_rd_en : (p_acc_rd_en && p_acc_rd_bank == gb)),
        .rd_addr(acc_use_c ? c_acc_rd_addr : p_acc_rd_addr),
        .rd_data(acc_q[gb]));
    end
  endgenerate

  assign opc = ins[7:0];
  assign d_mem = DMA_MEM(ins);
  assign d_bank = DMA_BANK(ins);
  assign d_chan = DMA_CHAN(ins);
  assign d_ddr = DMA_DDR_ADDR(ins);
  assign d_sram = DMA_SRAM_OFF(ins);
  assign d_line = DMA_LINE_BYTES(ins);
  assign d_dstr = DMA_DDR_STRIDE(ins);
  assign d_sstr = DMA_SRAM_STRIDE(ins);
  assign d_dps = DMA_DDR_PLANE_STRIDE(ins);
  assign d_sps = DMA_SRAM_PLANE_STRIDE(ins);
  assign wait_mask = WAIT_MASK(ins);

  always_comb begin
    dma_ok = (d_chan < DMA_CHANNELS) && (d_bank < NUM_BANKS) && (d_line != 0) && (DMA_LINES(ins) != 0) && (DMA_PLANES(ins) != 0) &&
             ((d_ddr | d_sram | d_line | d_dstr | d_sstr | d_dps | d_sps) & 32'hf) == 0;
    if (opc == OPC_DMA_ST[7:0]) dma_ok = dma_ok && (d_mem == MEM_O);
    else dma_ok = dma_ok && (d_mem <= MEM_LUT) && (d_mem != MEM_LUT || d_bank == 0);
  end

  always_comb begin
    all_idle = 1'b1;
    wait_ok = 1'b1;
    for (int c = 0; c < 8; c++) begin
      chan_busy[c] = (chan_cnt[c] != 0) || (push_q && push_chan_q == 4'(c));
      if (chan_busy[c]) all_idle = 1'b0;
      if (wait_mask[c] && chan_busy[c]) wait_ok = 1'b0;
    end
    wait_ppu_block = (wait_mask[8] || wait_mask[9]) && ppu_busy;
    if (wait_mask[9] && !all_idle) wait_ok = 1'b0;
    if (wait_ppu_block) wait_ok = 1'b0;
  end

  logic exec_now, retire;
  always_comb begin
    exec_now = (seq == S_RUN) && ins_valid;
    retire = 1'b0;
    ld_push = 1'b0;
    st_push = 1'b0;
    c_start = 1'b0;
    elt_req = 1'b0;
    if (exec_now) begin
      case (opc)
        OPC_NOP[7:0]: retire = 1'b1;
        OPC_WAIT[7:0]: retire = wait_ok;
        OPC_DMA_LD[7:0]: begin
          ld_push = dma_ok && !ld_full;
          retire = ld_push;
        end
        OPC_DMA_ST[7:0]: begin
          st_push = dma_ok && !st_full;
          retire = st_push;
        end
        OPC_CONV[7:0], OPC_DWCONV[7:0], OPC_POOLMAX[7:0]: begin
          c_start = !exec_started;
          retire = exec_started && c_done;
        end
        OPC_ELTWISE[7:0]: begin
          elt_req = !exec_started && !ppu_busy;
          retire = exec_started && !elt_req && !ppu_busy && !elt_ack;
        end
        default: retire = 1'b0;
      endcase
    end
  end
  assign ins_pop = retire || (exec_now && opc == OPC_HALT[7:0]);

  always_ff @(posedge clk) begin
    if (rst) begin
      seq <= S_IDLE;
      core_rst <= 1'b1;
      fetch_start <= 1'b0;
      done_flag <= 1'b0;
      err_flag <= 1'b0;
      halted_flag <= 1'b0;
      irq_en <= 1'b0;
      pc <= '0;
      err_code <= '0;
      exec_started <= 1'b0;
      prog_base <= '0;
      prog_count <= '0;
      trace_base <= '0;
      cnt_cycles <= '0;
      cnt_mac <= '0;
      cnt_rd_bytes <= '0;
      cnt_wr_bytes <= '0;
      cnt_stall_dma <= '0;
      cnt_ppu <= '0;
      cnt_stall_ppu <= '0;
      for (int c = 0; c < 8; c++) chan_cnt[c] <= '0;
    end else begin
      core_rst <= 1'b0;
      fetch_start <= 1'b0;
      if (s_write) begin
        case (s_address)
          5'(CSR_CTRL >> 2): begin
            irq_en <= s_writedata[2];
            if (s_writedata[1]) begin
              seq <= S_IDLE;
              core_rst <= 1'b1;
              done_flag <= 1'b0;
              err_flag <= 1'b0;
              halted_flag <= 1'b0;
              err_code <= '0;
            end else if (s_writedata[0] && (seq == S_IDLE)) begin
              seq <= S_START;
              core_rst <= 1'b1;
              done_flag <= 1'b0;
              err_flag <= 1'b0;
              halted_flag <= 1'b0;
              err_code <= '0;
              pc <= '0;
              exec_started <= 1'b0;
              cnt_cycles <= '0;
              cnt_mac <= '0;
              cnt_rd_bytes <= '0;
              cnt_wr_bytes <= '0;
              cnt_stall_dma <= '0;
              cnt_ppu <= '0;
              cnt_stall_ppu <= '0;
              for (int c = 0; c < 8; c++) chan_cnt[c] <= '0;
            end
          end
          5'(CSR_PROG_BASE >> 2): prog_base <= s_writedata;
          5'(CSR_PROG_COUNT >> 2): prog_count <= s_writedata;
          5'(CSR_TRACE_BASE >> 2): trace_base <= s_writedata;
          default: ;
        endcase
      end

      if (seq == S_START) begin
        fetch_start <= 1'b1;
        seq <= S_RUN;
      end

      if (seq == S_RUN || seq == S_HALT) begin
        cnt_cycles <= cnt_cycles + 64'd1;
        cnt_mac <= cnt_mac + 32'(c_mac_busy);
        cnt_ppu <= cnt_ppu + 32'(ppu_busy);
        cnt_rd_bytes <= cnt_rd_bytes + (beat_in ? 32'd16 : 32'd0);
        cnt_wr_bytes <= cnt_wr_bytes + (beat_out ? 32'd16 : 32'd0);
        if (exec_now && opc == OPC_WAIT[7:0] && !wait_ok) begin
          if (wait_ppu_block) cnt_stall_ppu <= cnt_stall_ppu + 32'd1;
          else cnt_stall_dma <= cnt_stall_dma + 32'd1;
        end
        if (exec_now && ((opc == OPC_DMA_LD[7:0] && ld_full) || (opc == OPC_DMA_ST[7:0] && st_full))) cnt_stall_dma <= cnt_stall_dma + 32'd1;
        if ((fin_req && !fin_ack) || (exec_now && opc == OPC_ELTWISE[7:0] && !exec_started && ppu_busy)) cnt_stall_ppu <= cnt_stall_ppu + 32'd1;
      end

      for (int c = 0; c < 8; c++) begin
        if (core_rst) chan_cnt[c] <= '0;
        else chan_cnt[c] <= chan_cnt[c] + 6'(push_q && push_chan_q == 4'(c)) - 6'(ld_done_d && ld_done_chan_d == 4'(c)) - 6'(st_done && st_done_chan == 4'(c));
      end

      if (seq == S_RUN) begin
        if (c_start || elt_req) exec_started <= 1'b1;
        if (retire) begin
          exec_started <= 1'b0;
          pc <= pc + 32'd1;
        end
        if (exec_now) begin
          if (opc == OPC_HALT[7:0]) begin
            seq <= S_HALT;
          end else if ((opc == OPC_DMA_LD[7:0] || opc == OPC_DMA_ST[7:0]) && !dma_ok) begin
            seq <= S_ERR;
            err_code <= ERR_BAD_PARAM;
          end else if (!(opc == OPC_NOP[7:0] || opc == OPC_WAIT[7:0] || opc == OPC_DMA_LD[7:0] || opc == OPC_DMA_ST[7:0] ||
                         opc == OPC_CONV[7:0] || opc == OPC_DWCONV[7:0] || opc == OPC_POOLMAX[7:0] || opc == OPC_ELTWISE[7:0])) begin
            seq <= S_ERR;
            err_code <= ERR_BAD_OPCODE;
          end
        end else if (!ins_valid && pc == prog_count) begin
          seq <= S_ERR;
          err_code <= ERR_BAD_PARAM;
        end
      end

      if (seq == S_HALT && all_idle && !ppu_busy && !c_active) begin
        seq <= S_IDLE;
        done_flag <= 1'b1;
        halted_flag <= 1'b1;
        if (bus_err) begin
          err_flag <= 1'b1;
          err_code <= ERR_BUS;
        end
      end

      if (seq == S_ERR) begin
        seq <= S_IDLE;
        done_flag <= 1'b1;
        err_flag <= 1'b1;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (rst || seq == S_START) bus_err <= 1'b0;
    else if (wm_writeresponsevalid && wm_response != 2'b00) bus_err <= 1'b1;
  end

  always_ff @(posedge clk) begin
    case (s_address)
      5'(CSR_ID >> 2): s_readdata <= NPU_ID;
      5'(CSR_VERSION >> 2): s_readdata <= NPU_VERSION;
      5'(CSR_CONFIG >> 2): s_readdata <= {8'(A_BANK_BYTES >> 10), 8'(ACC_DEPTH >> 4), 8'(COUT_L), 8'(CIN_L)};
      5'(CSR_CTRL >> 2): s_readdata <= {29'd0, irq_en, 2'd0};
      5'(CSR_STATUS >> 2): s_readdata <= {28'd0, halted_flag, err_flag, done_flag, seq != S_IDLE};
      5'(CSR_PROG_BASE >> 2): s_readdata <= prog_base;
      5'(CSR_PROG_COUNT >> 2): s_readdata <= prog_count;
      5'(CSR_PC >> 2): s_readdata <= pc;
      5'(CSR_ERR_CODE >> 2): s_readdata <= err_code;
      5'(CSR_CYCLES_LO >> 2): s_readdata <= cnt_cycles[31:0];
      5'(CSR_CYCLES_HI >> 2): s_readdata <= cnt_cycles[63:32];
      5'(CSR_MAC_BUSY >> 2): s_readdata <= cnt_mac;
      5'(CSR_DMA_RD_BYTES >> 2): s_readdata <= cnt_rd_bytes;
      5'(CSR_DMA_WR_BYTES >> 2): s_readdata <= cnt_wr_bytes;
      5'(CSR_STALL_DMA >> 2): s_readdata <= cnt_stall_dma;
      5'(CSR_TRACE_BASE >> 2): s_readdata <= trace_base;
      5'(CSR_PPU_BUSY >> 2): s_readdata <= cnt_ppu;
      5'(CSR_STALL_PPU >> 2): s_readdata <= cnt_stall_ppu;
      default: s_readdata <= 32'd0;
    endcase
  end

  assign irq = irq_en && done_flag;
endmodule
