onerror {resume}
noview objects
noview processes
noview library
catch {noview sim}
catch {wm state . zoomed}
quietly WaveActivateNextPane {} 0
add wave -noupdate -divider {Clock and sequencer}
add wave -noupdate /tb_npu/clk
add wave -noupdate /tb_npu/rst
add wave -noupdate -radix unsigned /tb_npu/dut/seq
add wave -noupdate -radix unsigned /tb_npu/dut/pc
add wave -noupdate -radix hexadecimal /tb_npu/dut/opc
add wave -noupdate /tb_npu/dut/ins_valid
add wave -noupdate /tb_npu/dut/ins_pop
add wave -noupdate -divider {CSR (ARM side)}
add wave -noupdate -radix unsigned /tb_npu/s_address
add wave -noupdate /tb_npu/s_write
add wave -noupdate /tb_npu/s_read
add wave -noupdate -radix hexadecimal /tb_npu/s_writedata
add wave -noupdate -radix hexadecimal /tb_npu/s_readdata
add wave -noupdate -divider {Avalon read master}
add wave -noupdate /tb_npu/rm_read
add wave -noupdate /tb_npu/rm_waitrequest
add wave -noupdate -radix hexadecimal /tb_npu/rm_address
add wave -noupdate -radix unsigned /tb_npu/rm_burstcount
add wave -noupdate /tb_npu/rm_readdatavalid
add wave -noupdate /tb_npu/dut/ld_push
add wave -noupdate /tb_npu/dut/ld_done
add wave -noupdate -divider {Avalon write master}
add wave -noupdate /tb_npu/wm_write
add wave -noupdate /tb_npu/wm_waitrequest
add wave -noupdate -radix hexadecimal /tb_npu/wm_address
add wave -noupdate -radix unsigned /tb_npu/wm_burstcount
add wave -noupdate /tb_npu/wm_writeresponsevalid
add wave -noupdate /tb_npu/dut/st_push
add wave -noupdate /tb_npu/dut/st_done
add wave -noupdate -divider {Compute and MAC}
add wave -noupdate /tb_npu/dut/c_start
add wave -noupdate /tb_npu/dut/u_compute/state
add wave -noupdate /tb_npu/dut/c_active
add wave -noupdate /tb_npu/dut/c_mac_busy
add wave -noupdate /tb_npu/dut/c_a_rd_en
add wave -noupdate /tb_npu/dut/c_w_rd_en
add wave -noupdate /tb_npu/dut/u_compute/u_mac/in_valid
add wave -noupdate /tb_npu/dut/u_compute/u_mac/out_valid
add wave -noupdate /tb_npu/dut/c_acc_wr_en
add wave -noupdate /tb_npu/dut/c_done
add wave -noupdate -divider PPU
add wave -noupdate /tb_npu/dut/fin_req
add wave -noupdate /tb_npu/dut/fin_ack
add wave -noupdate /tb_npu/dut/ppu_busy
add wave -noupdate /tb_npu/dut/p_o_wr_en
add wave -noupdate -divider End
add wave -noupdate /tb_npu/dut/done_flag
add wave -noupdate /tb_npu/dut/halted_flag
add wave -noupdate -radix unsigned /tb_npu/dut/cnt_cycles
configure wave -namecolwidth 260
configure wave -valuecolwidth 90
configure wave -timelineunits us
update
after 1500
WaveRestoreZoom {0 ns} {67300 ns}
