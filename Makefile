ROOT := $(abspath .)
LOGS ?= $(abspath $(ROOT)/../logs)
ELOGS := $(LOGS)/danh_gia
PLOGS := $(LOGS)/pc
BUILD := $(ROOT)/build
TP := $(ROOT)/third_party
TF_VER := $(shell sed -n 's/^TENSORFLOW_VERSION=//p' $(TP)/TFLITE_VERSION)
FB_VER := $(shell sed -n 's/^FLATBUFFERS_VERSION=//p' $(TP)/TFLITE_VERSION)
TF_URL := $(shell sed -n 's/^TENSORFLOW_URL=//p' $(TP)/TFLITE_VERSION)
FB_URL := $(shell sed -n 's/^FLATBUFFERS_URL=//p' $(TP)/TFLITE_VERSION)
TF_SRC := $(TP)/tensorflow-$(TF_VER)
FB_SRC := $(TP)/flatbuffers-$(FB_VER)

.PHONY: third_party models models-sha

third_party: $(TF_SRC)/.ok $(FB_SRC)/.ok

$(TF_SRC)/.ok:
	mkdir -p $(TP)/dl
	curl -fsSL -o $(TP)/dl/tensorflow-$(TF_VER).tar.gz $(TF_URL)
	tar -xzf $(TP)/dl/tensorflow-$(TF_VER).tar.gz -C $(TP)
	touch $@

$(FB_SRC)/.ok:
	mkdir -p $(TP)/dl
	curl -fsSL -o $(TP)/dl/flatbuffers-$(FB_VER).tar.gz $(FB_URL)
	tar -xzf $(TP)/dl/flatbuffers-$(FB_VER).tar.gz -C $(TP)
	touch $@

models:
	while read name url; do [ -f models/$$name ] || curl -fsSL -o models/$$name $$url; done < models/MODELS.list
	cd models && sha256sum -c MODELS.sha256

models-sha:
	cd models && sha256sum $$(cut -d' ' -f1 MODELS.list) > MODELS.sha256

TFL_X86 := $(BUILD)/tflite_x86
TFL_ARM := $(BUILD)/tflite_arm
JOBS ?= 4

.PHONY: tflite_x86 tflite_arm

tflite_x86: $(TFL_X86)/libtensorflow-lite.a

$(TFL_X86)/libtensorflow-lite.a: $(TF_SRC)/.ok
	cmake -S $(TF_SRC)/tensorflow/lite -B $(TFL_X86) -G Ninja -DCMAKE_BUILD_TYPE=Release -DTFLITE_ENABLE_XNNPACK=OFF -DTFLITE_ENABLE_GPU=OFF -DTFLITE_ENABLE_NNAPI=OFF -DTFLITE_ENABLE_EXTERNAL_DELEGATE=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
	cmake --build $(TFL_X86) --target tensorflow-lite -j $(JOBS)

ARM_TUNE := -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard

tflite_arm: $(TFL_ARM)/libtensorflow-lite.a

HOST_FLATC := $(BUILD)/host_flatc

$(HOST_FLATC)/flatc: $(FB_SRC)/.ok
	cmake -S $(FB_SRC) -B $(HOST_FLATC) -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLATBUFFERS_BUILD_TESTS=OFF -DFLATBUFFERS_BUILD_FLATLIB=OFF -DFLATBUFFERS_BUILD_FLATHASH=OFF
	cmake --build $(HOST_FLATC) --target flatc -j $(JOBS)

$(TFL_ARM)/libtensorflow-lite.a: $(TF_SRC)/.ok $(HOST_FLATC)/flatc
	cmake -S $(TF_SRC)/tensorflow/lite -B $(TFL_ARM) -G Ninja -DTFLITE_HOST_TOOLS_DIR=$(HOST_FLATC) -DFLATC_BIN=$(HOST_FLATC)/flatc -DCMAKE_BUILD_TYPE=Release -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=armv7 -DCMAKE_C_COMPILER=arm-linux-gnueabihf-gcc -DCMAKE_CXX_COMPILER=arm-linux-gnueabihf-g++ "-DCMAKE_C_FLAGS=$(ARM_TUNE)" "-DCMAKE_CXX_FLAGS=$(ARM_TUNE)" -DTFLITE_ENABLE_XNNPACK=ON -DTFLITE_ENABLE_GPU=OFF -DTFLITE_ENABLE_NNAPI=OFF -DTFLITE_ENABLE_EXTERNAL_DELEGATE=OFF -DXNNPACK_ENABLE_ARM_BF16=OFF -DXNNPACK_ENABLE_ARM_I8MM=OFF
	cmake --build $(TFL_ARM) --target tensorflow-lite -j $(JOBS)

CXX ?= g++
HOSTCXXFLAGS := -std=c++17 -O2 -Wall -Wextra
GEN := $(BUILD)/gen
TOOLS := $(BUILD)/tools

.PHONY: tools gen check-nocomment

tools: $(TOOLS)/check_nocomment $(TOOLS)/gen_isa $(TOOLS)/snippet $(TOOLS)/kiem_so $(TOOLS)/mau_word $(TOOLS)/ghep $(TOOLS)/sua_docx

$(TOOLS)/check_nocomment: tools/check_nocomment.cc
	mkdir -p $(TOOLS)
	$(CXX) $(HOSTCXXFLAGS) -o $@ $<

$(TOOLS)/gen_isa: tools/gen_isa.cc isa/npu_isa.def
	mkdir -p $(TOOLS)
	$(CXX) $(HOSTCXXFLAGS) -Iisa -o $@ $<

gen: $(GEN)/npu_isa.h $(GEN)/npu_isa.svh

$(GEN)/npu_isa.h $(GEN)/npu_isa.svh: $(TOOLS)/gen_isa
	mkdir -p $(GEN)
	$(TOOLS)/gen_isa $(GEN)/npu_isa.h $(GEN)/npu_isa.svh

check-nocomment: $(TOOLS)/check_nocomment gen
	$(TOOLS)/check_nocomment Makefile isa tools golden npusim compiler rtl tb runtime bench quartus board $(GEN)

QUARTUS_BIN ?= /mnt/d/intelFPGA_lite/18.1/quartus/bin64
QBUILD ?= /mnt/d/NPU_build
ARM_CXX := arm-linux-gnueabihf-g++
ARM_CC := arm-linux-gnueabihf-gcc
ARM_FLAGS := -static -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard

.PHONY: arm-hello

arm-hello:
	verilator --version
	mkdir -p $(BUILD)/arm_hello
	printf '%s\n' '#include <stdio.h>' 'int main(void){printf("hello cortex-a9\\n");return 0;}' > $(BUILD)/arm_hello/hello.c
	$(ARM_CC) $(ARM_FLAGS) $(BUILD)/arm_hello/hello.c -o $(BUILD)/arm_hello/hello
	file $(BUILD)/arm_hello/hello
	"$(QUARTUS_BIN)/quartus_sh.exe" --version
	mkdir -p $(QBUILD)
	wslpath -w $(QBUILD)

QDEVICE := 5CSXFC6D6F31C6
PROBE_SRC := rtl/npu_ram_sdp.sv rtl/npu_mac_array.sv rtl/npu_ppu_lane.sv quartus/resource_probe.sv
PROBE_DIR ?= resource_probe
PROBE_PARAMS ?=

.PHONY: resource-probe resource-probe-report

resource-probe:
	mkdir -p $(QBUILD)/$(PROBE_DIR)
	cp $(PROBE_SRC) quartus/resource_probe.sdc $(QBUILD)/$(PROBE_DIR)/
	printf '%s\n' 'set_global_assignment -name FAMILY "Cyclone V"' 'set_global_assignment -name DEVICE $(QDEVICE)' 'set_global_assignment -name TOP_LEVEL_ENTITY resource_probe' 'set_global_assignment -name SDC_FILE resource_probe.sdc' 'set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files' 'set_global_assignment -name NUM_PARALLEL_PROCESSORS 4' > $(QBUILD)/$(PROBE_DIR)/resource_probe.qsf
	for f in $(notdir $(PROBE_SRC)); do printf 'set_global_assignment -name SYSTEMVERILOG_FILE %s\n' $$f >> $(QBUILD)/$(PROBE_DIR)/resource_probe.qsf; done
	for p in $(PROBE_PARAMS); do echo $$p | tr '=' ' ' | xargs printf 'set_parameter -name %s %s\n' >> $(QBUILD)/$(PROBE_DIR)/resource_probe.qsf; done
	cd $(QBUILD)/$(PROBE_DIR) && "$(QUARTUS_BIN)/quartus_sh.exe" --flow compile resource_probe > quartus.log 2>&1
	$(MAKE) --no-print-directory resource-probe-report

TFL_INC := -I$(TF_SRC) -I$(TFL_X86)/flatbuffers/include -I$(TFL_X86)/gemmlowp -I$(TFL_X86)/ruy -I$(TFL_X86)/abseil-cpp -I$(TFL_X86)/eigen
TFL_LIBS = -Wl,--start-group $(shell find $(TFL_X86) -name '*.a' 2>/dev/null) -Wl,--end-group -lpthread -ldl
SW_INC := -Icompiler -Igolden -Inpusim -Iruntime -I$(GEN) $(TFL_INC)
SWCXXFLAGS := -std=c++17 -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare $(SW_INC)
OBJ := $(BUILD)/obj
GOLDEN_SRC := compiler/tfl_model.cc golden/golden.cc
GOLDEN_OBJ := $(patsubst %.cc,$(OBJ)/%.o,$(GOLDEN_SRC))

$(OBJ)/%.o: %.cc gen | $(TFL_X86)/libtensorflow-lite.a
	mkdir -p $(dir $@)
	$(CXX) $(SWCXXFLAGS) -MMD -c -o $@ $<

-include $(shell find $(OBJ) -name '*.d' 2>/dev/null)

$(BUILD)/bin/tflite_ops: tools/tflite_ops.cc
	mkdir -p $(dir $@)
	$(CXX) $(HOSTCXXFLAGS) -I$(TF_SRC) -I$(FB_SRC)/include -o $@ $<

$(BUILD)/bin/golden_test: $(OBJ)/golden/golden_test.o $(GOLDEN_OBJ)
	mkdir -p $(dir $@)
	$(CXX) -o $@ $^ $(TFL_LIBS)

$(BUILD)/bin/model_test: $(OBJ)/golden/model_test.o $(GOLDEN_OBJ)
	mkdir -p $(dir $@)
	$(CXX) -o $@ $^ $(TFL_LIBS)

MODELS := $(addprefix models/,$(shell cut -d' ' -f1 models/MODELS.list))

.PHONY: inventory test-golden

inventory: $(BUILD)/bin/tflite_ops
	cd models && sha256sum -c MODELS.sha256
	mkdir -p $(PLOGS)
	$(BUILD)/bin/tflite_ops $(MODELS) > $(PLOGS)/inventory.md

test-golden: $(BUILD)/bin/golden_test $(BUILD)/bin/model_test
	$(BUILD)/bin/golden_test 400
	for m in $(MODELS); do $(BUILD)/bin/model_test $$m 3 || exit 1; done

NPUCC_SRC := compiler/compiler.cc compiler/runner.cc npusim/npusim.cc
NPUCC_OBJ := $(GOLDEN_OBJ) $(patsubst %.cc,$(OBJ)/%.o,$(NPUCC_SRC))

$(BUILD)/bin/npusim_test: $(OBJ)/npusim/npusim_test.o $(NPUCC_OBJ)
	mkdir -p $(dir $@)
	$(CXX) -o $@ $^ $(TFL_LIBS)

.PHONY: test-npusim

test-npusim: $(BUILD)/bin/npusim_test
	$(BUILD)/bin/npusim_test 3 $(MODELS)

resource-probe-report:
	grep -E "Logic utilization|Total registers|Total block memory|Total RAM Blocks|Total DSP|Total pins" $(QBUILD)/$(PROBE_DIR)/output_files/resource_probe.fit.summary
	grep -A12 "Slow 1100mV 85C Model Fmax Summary" $(QBUILD)/$(PROBE_DIR)/output_files/resource_probe.sta.rpt | grep -E "MHz"
	grep -A12 "Slow 1100mV 0C Model Fmax Summary" $(QBUILD)/$(PROBE_DIR)/output_files/resource_probe.sta.rpt | grep -E "MHz"

VL_ROOT := $(shell verilator --getenv VERILATOR_ROOT)
VL_TOP := $(BUILD)/vl_top
RTL_SRC := rtl/npu_fifo.sv rtl/npu_ram_sdp.sv rtl/npu_mac_array.sv rtl/npu_ppu_lane.sv rtl/npu_ppu.sv rtl/npu_compute.sv rtl/npu_rd.sv rtl/npu_wr.sv rtl/npu_top.sv
VL_FLAGS := --cc -O3 --x-assign fast --x-initial fast -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM --build -j 6
VL_INC := -I$(VL_TOP) -I$(VL_ROOT)/include -I$(VL_ROOT)/include/vltstd

$(VL_TOP)/Vnpu_top__ALL.a: $(RTL_SRC) $(GEN)/npu_isa.svh
	verilator $(VL_FLAGS) --top-module npu_top -Mdir $(VL_TOP) $(GEN)/npu_isa.svh $(RTL_SRC)

$(OBJ)/tb/%.o: tb/%.cc $(VL_TOP)/Vnpu_top__ALL.a | gen $(TFL_X86)/libtensorflow-lite.a
	mkdir -p $(dir $@)
	$(CXX) $(SWCXXFLAGS) $(VL_INC) -MMD -c -o $@ $<

$(BUILD)/bin/rtl_test: $(OBJ)/tb/rtl_test.o $(OBJ)/tb/rtl_backend.o $(NPUCC_OBJ) $(VL_TOP)/Vnpu_top__ALL.a
	mkdir -p $(dir $@)
	$(CXX) -o $@ $^ $(VL_TOP)/libverilated.a $(TFL_LIBS) -latomic

.PHONY: rtl-lint test-rtl

rtl-lint: $(GEN)/npu_isa.svh
	verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM --top-module npu_top $(GEN)/npu_isa.svh $(RTL_SRC)

test-rtl: $(BUILD)/bin/rtl_test
	$(BUILD)/bin/rtl_test stress models/person_detect.tflite
	$(BUILD)/bin/rtl_test nominal $(MODELS)

TFL_ARM_INC := -I$(TF_SRC) -I$(TFL_ARM)/flatbuffers/include -I$(TFL_ARM)/gemmlowp -I$(TFL_ARM)/ruy -I$(TFL_ARM)/abseil-cpp -I$(TFL_ARM)/eigen -I$(TFL_ARM)/pthreadpool-source/include -I$(TFL_ARM)/xnnpack/include
TFL_ARM_LIBS = -Wl,--start-group $(shell find $(TFL_ARM) -name '*.a' 2>/dev/null) -Wl,--end-group -lpthread -ldl -lm

$(BUILD)/arm/cpu_bench: bench/cpu_bench.cc runtime/tflite_fixups.h $(TFL_ARM)/libtensorflow-lite.a
	mkdir -p $(dir $@)
	$(ARM_CXX) -std=c++17 $(ARM_FLAGS) -Iruntime $(TFL_ARM_INC) -o $@ bench/cpu_bench.cc $(TFL_ARM_LIBS)

.PHONY: bench-arm
bench-arm: $(BUILD)/arm/cpu_bench
	file $(BUILD)/arm/cpu_bench

$(BUILD)/bin/board_prep_test: $(OBJ)/tb/board_prep_test.o $(OBJ)/tb/rtl_backend.o $(OBJ)/runtime/npu_diag.o $(NPUCC_OBJ) $(VL_TOP)/Vnpu_top__ALL.a
	mkdir -p $(dir $@)
	$(CXX) -o $@ $^ $(VL_TOP)/libverilated.a $(TFL_LIBS) -latomic

.PHONY: test-board-prep
test-board-prep: $(BUILD)/bin/board_prep_test
	$(BUILD)/bin/board_prep_test models/person_detect.tflite models/mobilenet_v2_1.0_224_INT8.tflite

ARM_OBJ := $(BUILD)/arm/obj
ARM_SWFLAGS := -std=c++17 $(ARM_FLAGS) -Wall -Wno-sign-compare -Wno-unused-parameter -Icompiler -Igolden -Inpusim -Iruntime -I$(GEN) -Ithird_party/stb $(TFL_ARM_INC)
ARM_CORE_SRC := compiler/tfl_model.cc golden/golden.cc compiler/compiler.cc compiler/runner.cc npusim/npusim.cc runtime/npu_board.cc runtime/npu_diag.cc runtime/npu_delegate.cc third_party/tensorflow-$(TF_VER)/tensorflow/lite/delegates/utils/simple_delegate.cc
ARM_CORE_OBJ := $(patsubst %.cc,$(ARM_OBJ)/%.o,$(ARM_CORE_SRC))
ARM_APPS := npu_probe dma_loopback run_model npu_tflite cpu_freq layer_prof npu_demo npu_classify xnn_diff op_diff img_eval rigor yolo_eval hang_test

$(ARM_OBJ)/%.o: %.cc $(GEN)/npu_isa.h $(TFL_ARM)/libtensorflow-lite.a
	mkdir -p $(dir $@)
	$(ARM_CXX) $(ARM_SWFLAGS) -MMD -c -o $@ $<

-include $(shell find $(ARM_OBJ) -name '*.d' 2>/dev/null)

$(addprefix $(BUILD)/arm/,$(ARM_APPS)): $(BUILD)/arm/%: $(ARM_OBJ)/bench/%.o $(ARM_CORE_OBJ)
	$(ARM_CXX) $(ARM_FLAGS) -o $@ $^ $(TFL_ARM_LIBS)

.PHONY: arm
arm: $(addprefix $(BUILD)/arm/,$(ARM_APPS)) $(BUILD)/arm/cpu_bench
	file $^

SYNTH_DIR ?= npu_synth

.PHONY: synth synth-report

synth: $(GEN)/npu_isa.svh
	mkdir -p $(QBUILD)/$(SYNTH_DIR)
	cp $(GEN)/npu_isa.svh $(QBUILD)/$(SYNTH_DIR)/npu_isa_pkg.sv
	cp $(RTL_SRC) quartus/npu_synth.sdc $(QBUILD)/$(SYNTH_DIR)/
	printf '%s\n' 'set_global_assignment -name FAMILY "Cyclone V"' 'set_global_assignment -name DEVICE $(QDEVICE)' 'set_global_assignment -name TOP_LEVEL_ENTITY npu_top' 'set_global_assignment -name SDC_FILE npu_synth.sdc' 'set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files' 'set_global_assignment -name NUM_PARALLEL_PROCESSORS 4' 'set_global_assignment -name SYSTEMVERILOG_FILE npu_isa_pkg.sv' 'set_global_assignment -name AUTO_SHIFT_REGISTER_RECOGNITION OFF' 'set_global_assignment -name REMOVE_DUPLICATE_REGISTERS OFF' 'set_instance_assignment -name MAX_FANOUT 64 -to *g_wsel*' 'set_instance_assignment -name MAX_FANOUT 16 -to *w_data_q*' 'set_instance_assignment -name MAX_FANOUT 32 -to *u_ppu|state*' 'set_instance_assignment -name VIRTUAL_PIN ON -to rst' 'set_instance_assignment -name VIRTUAL_PIN ON -to irq' 'set_instance_assignment -name VIRTUAL_PIN ON -to s_*' 'set_instance_assignment -name VIRTUAL_PIN ON -to rm_*' 'set_instance_assignment -name VIRTUAL_PIN ON -to wm_*' > $(QBUILD)/$(SYNTH_DIR)/npu_top.qsf
	for f in $(notdir $(RTL_SRC)); do printf 'set_global_assignment -name SYSTEMVERILOG_FILE %s\n' $$f >> $(QBUILD)/$(SYNTH_DIR)/npu_top.qsf; done
	cd $(QBUILD)/$(SYNTH_DIR) && "$(QUARTUS_BIN)/quartus_sh.exe" --flow compile npu_top > quartus.log 2>&1
	cd $(QBUILD)/$(SYNTH_DIR)/output_files && "$(QUARTUS_BIN)/quartus_cpf.exe" -c -o bitstream_compression=on npu_top.sof npu_top.rbf >> ../quartus.log 2>&1
	$(MAKE) --no-print-directory synth-report

synth-report:
	grep -E "Logic utilization|Total registers|Total block memory|Total RAM Blocks|Total DSP|Total pins" $(QBUILD)/$(SYNTH_DIR)/output_files/npu_top.fit.summary
	grep -A12 "Slow 1100mV 85C Model Fmax Summary" $(QBUILD)/$(SYNTH_DIR)/output_files/npu_top.sta.rpt | grep -E "MHz"
	grep -A12 "Slow 1100mV 0C Model Fmax Summary" $(QBUILD)/$(SYNTH_DIR)/output_files/npu_top.sta.rpt | grep -E "MHz"
	ls -la $(QBUILD)/$(SYNTH_DIR)/output_files/npu_top.sof $(QBUILD)/$(SYNTH_DIR)/output_files/npu_top.rbf

VL_LANE := $(BUILD)/vl_lane

$(VL_LANE)/Vnpu_ppu_lane__ALL.a: rtl/npu_ppu_lane.sv
	verilator $(VL_FLAGS) --top-module npu_ppu_lane -Mdir $(VL_LANE) rtl/npu_ppu_lane.sv

$(BUILD)/bin/ppu_lane_test: tb/ppu_lane_test.cc $(VL_LANE)/Vnpu_ppu_lane__ALL.a
	mkdir -p $(dir $@)
	$(CXX) $(SWCXXFLAGS) -I$(VL_LANE) -I$(VL_ROOT)/include -I$(VL_ROOT)/include/vltstd -o $@ $< $(VL_LANE)/Vnpu_ppu_lane__ALL.a $(VL_LANE)/libverilated.a $(TFL_LIBS) -latomic

.PHONY: test-ppu
test-ppu: $(BUILD)/bin/ppu_lane_test
	$(BUILD)/bin/ppu_lane_test 300000

UART_PORT ?= COM12
UART_BAUD ?= 921600
BLOG := $(BUILD)/board_logs
BSTAGE := $(BUILD)/board_stage
UARTCTL := $(BUILD)/win/uartctl.exe
UARTW = $(UARTCTL) $(UART_PORT)
ULOG = "$$(wslpath -w $(BLOG)/uart.log)"
UARTX = $(UARTW) $(UART_BAUD) $(ULOG)
BOARD_DIR := /root/npu
CPU_RUNS ?= 100

$(UARTCTL): tools/uartctl.cc tools/sha256.h
	mkdir -p $(dir $@)
	x86_64-w64-mingw32-g++ -std=c++17 -O2 -static -Itools -o $@ tools/uartctl.cc

.PHONY: board-login board-put-cpu board-cpu board-get-logs

.PHONY: board-unlock
board-unlock:
	@n=$$(tasklist.exe 2>/dev/null | grep -ci "^uartctl.exe"); if [ "$$n" -gt 0 ]; then taskkill.exe /IM uartctl.exe /F; echo "[board-unlock] da dung $$n tien trinh uartctl.exe, cong $(UART_PORT) duoc giai phong"; else echo "[board-unlock] khong co uartctl.exe nao dang chay"; fi

board-login: $(UARTCTL)
	mkdir -p $(BLOG)
	$(UARTX) login 20 || ($(UARTW) 115200 $(ULOG) login 90 && $(UARTW) 115200 $(ULOG) setbaud $(UART_BAUD))
	$(UARTX) run 10 "echo 0 > /proc/sys/kernel/sysrq; mkdir -p $(BOARD_DIR)/models $(BOARD_DIR)/logs && uname -a"

board-put-cpu: board-login $(BUILD)/arm/cpu_bench
	mkdir -p $(BSTAGE)
	arm-linux-gnueabihf-strip -o $(BSTAGE)/cpu_bench $(BUILD)/arm/cpu_bench
	for f in $(BSTAGE)/cpu_bench $(MODELS); do gzip -9 -n -c $$f > $(BSTAGE)/$$(basename $$f).gz; done
	$(UARTX) put "$$(wslpath -w $(BSTAGE)/cpu_bench.gz)" $(BOARD_DIR)/cpu_bench.gz
	for m in $(notdir $(MODELS)); do $(UARTX) put "$$(wslpath -w $(BSTAGE)/$$m.gz)" $(BOARD_DIR)/models/$$m.gz || exit 1; done
	$(UARTX) run 120 "cd $(BOARD_DIR) && gunzip -c cpu_bench.gz > cpu_bench && chmod +x cpu_bench && for m in models/*.gz; do gunzip -c \$$m > \$${m%.gz}; done && ls -la . models"

board-cpu: board-put-cpu
	$(UARTX) run 7200 "cd $(BOARD_DIR) && grep -E 'processor|BogoMIPS|Features' /proc/cpuinfo > logs/cpuinfo.txt; for m in $(basename $(notdir $(MODELS))); do ./cpu_bench models/\$$m.tflite $(CPU_RUNS) 10 16 > logs/cpu_\$$m.txt 2>&1 || echo FAIL \$$m; done; echo cpu-done"
	$(MAKE) --no-print-directory board-get-logs

board-get-logs: board-login
	mkdir -p $(BLOG)
	for f in $$($(UARTX) run 20 "ls $(BOARD_DIR)/logs" | tr -d '\r'); do $(UARTX) get $(BOARD_DIR)/logs/$$f "$$(wslpath -w $(BLOG)/$$f)" || exit 1; done
	ls -la $(BLOG)

SOC_DIR ?= npu_soc
NPU_MHZ ?= 100.0
SOC := $(QBUILD)/$(SOC_DIR)
QSYS_BIN := $(QUARTUS_BIN)/../sopc_builder/bin

.PHONY: soc-qsys soc soc-report

soc-qsys: $(GEN)/npu_isa.svh
	mkdir -p $(SOC)/npu_rtl
	cp -r third_party/terasic_ghrd/. $(SOC)/
	cp $(GEN)/npu_isa.svh $(SOC)/npu_rtl/npu_isa_pkg.sv
	cp $(RTL_SRC) $(SOC)/npu_rtl/
	cp quartus/npu_hw.tcl $(SOC)/
	sed 's/\$$::env(NPU_MHZ)/$(NPU_MHZ)/' quartus/soc_add_npu.tcl > $(SOC)/soc_add_npu.tcl
	cd $(SOC) && "$(QSYS_BIN)/qsys-script.exe" --script=soc_add_npu.tcl --search-path=".,$$" > qsys_script.log 2>&1; tail -20 $(SOC)/qsys_script.log
	cd $(SOC) && "$(QSYS_BIN)/qsys-generate.exe" soc_system.qsys --synthesis=VERILOG --search-path=".,$$" --family="Cyclone V" --part=$(QDEVICE) > qsys_generate.log 2>&1; grep -E "Error|error:|Warning" $(SOC)/qsys_generate.log | head -40; grep -c "Error" $(SOC)/qsys_generate.log | grep -qx 0

soc: soc-qsys
	sed -i '/intr_capturer/d' $(SOC)/DE10_Standard_GHRD.qsf
	printf '%s\n' '' 'set_global_assignment -name NUM_PARALLEL_PROCESSORS 4' 'set_global_assignment -name AUTO_SHIFT_REGISTER_RECOGNITION OFF' 'set_global_assignment -name REMOVE_DUPLICATE_REGISTERS OFF' 'set_instance_assignment -name MAX_FANOUT 64 -to *g_wsel*' 'set_instance_assignment -name MAX_FANOUT 16 -to *w_data_q*' 'set_instance_assignment -name MAX_FANOUT 32 -to *u_ppu|state*' >> $(SOC)/DE10_Standard_GHRD.qsf
	cd $(SOC) && "$(QUARTUS_BIN)/quartus_sh.exe" --flow compile DE10_Standard_GHRD > quartus.log 2>&1; tail -3 $(SOC)/quartus.log
	cd $(SOC)/output_files && "$(QUARTUS_BIN)/quartus_cpf.exe" -c -o bitstream_compression=on DE10_Standard_GHRD.sof DE10_Standard_GHRD.rbf >> ../quartus.log 2>&1
	$(MAKE) --no-print-directory soc-report

soc-report:
	grep -E "Logic utilization|Total registers|Total block memory|Total RAM Blocks|Total DSP|Total pins|Total PLL" $(SOC)/output_files/DE10_Standard_GHRD.fit.summary
	grep -B2 -A30 "Slow 1100mV 85C Model Fmax Summary" $(SOC)/output_files/DE10_Standard_GHRD.sta.rpt | grep -E "MHz"
	grep -B2 -A30 "Slow 1100mV 0C Model Fmax Summary" $(SOC)/output_files/DE10_Standard_GHRD.sta.rpt | grep -E "MHz"
	grep -A20 "Slow 1100mV 85C Model Setup Summary" $(SOC)/output_files/DE10_Standard_GHRD.sta.rpt | grep -E "^; [^S]"
	ls -la $(SOC)/output_files/DE10_Standard_GHRD.sof $(SOC)/output_files/DE10_Standard_GHRD.rbf

DELEGATE_OBJ := $(OBJ)/runtime/npu_delegate.o $(OBJ)/runtime/npu_board.o $(OBJ)/third_party/tensorflow-$(TF_VER)/tensorflow/lite/delegates/utils/simple_delegate.o

$(BUILD)/bin/npu_tflite: $(OBJ)/bench/npu_tflite.o $(DELEGATE_OBJ) $(NPUCC_OBJ)
	mkdir -p $(dir $@)
	$(CXX) -o $@ $^ $(TFL_LIBS)

.PHONY: test-delegate-sim
test-delegate-sim: $(BUILD)/bin/npu_tflite
	for m in $(MODELS); do $(BUILD)/bin/npu_tflite $$m $(BUILD)/delegate_sim.log sim 3 2 2 2 || exit 1; done

SOF := $(SOC)/output_files/DE10_Standard_GHRD.sof
NPU_RUNS ?= 100

.PHONY: board-put-npu board-fpga board-npu board-all

board-put-npu: board-login arm
	mkdir -p $(BSTAGE)
	for a in $(ARM_APPS); do arm-linux-gnueabihf-strip -o $(BSTAGE)/$$a $(BUILD)/arm/$$a && gzip -9 -n -c $(BSTAGE)/$$a > $(BSTAGE)/$$a.gz || exit 1; done
	for a in $(ARM_APPS); do $(UARTX) put "$$(wslpath -w $(BSTAGE)/$$a.gz)" $(BOARD_DIR)/$$a.gz || exit 1; done
	$(UARTX) run 120 "cd $(BOARD_DIR) && for a in $(ARM_APPS); do gunzip -c \$$a.gz > \$$a && chmod +x \$$a; done && ls -la"

board-fpga: board-login
	@[ -f "$(SOF)" ] || { echo "[board-fpga] LOI: khong thay file cau hinh FPGA $(SOF). Chay 'make soc' de bien dich lai hoac kiem tra o D:."; exit 1; }
	$(UARTX) run 10 "rm -f $(BOARD_DIR)/fpga_boot_id; devmem 0xFFD0501C 32 7; devmem 0xFFD0501C"
	cd $(dir $(SOF)) && "$(QUARTUS_BIN)/quartus_pgm.exe" -c 1 -m jtag -o "p;$(notdir $(SOF))@2" > $(BLOG)/quartus_pgm.log 2>&1; tail -3 $(BLOG)/quartus_pgm.log; grep -q "was successful" $(BLOG)/quartus_pgm.log || { echo "[board-fpga] LOI: nap JTAG that bai (log $(BLOG)/quartus_pgm.log). Kiem tra cap USB-Blaster: \"$(QUARTUS_BIN)/quartus_pgm.exe\" -l phai thay DE-SoC."; exit 1; }
	$(UARTX) run 10 "devmem 0xFFD0501C 32 0; devmem 0xFF800000 32 0x19; devmem 0xFFD0501C; devmem 0xFF706000; mkdir -p $(BOARD_DIR) && cat /proc/sys/kernel/random/boot_id > $(BOARD_DIR)/fpga_boot_id"
	$(UARTX) run 30 "cd $(BOARD_DIR) && ./npu_probe logs/probe.txt"

board-npu: board-put-npu board-fpga
	$(UARTX) run 300 "cd $(BOARD_DIR) && ./dma_loopback cpu logs/devmem.txt; ./dma_loopback npu logs/dma_npu.txt $(NPU_MHZ)"
	for m in $(basename $(notdir $(MODELS))); do $(UARTX) run 3600 "cd $(BOARD_DIR) && ./run_model models/$$m.tflite logs/run_$$m.txt 1 $(NPU_RUNS) 3 $(NPU_MHZ)" || true; done
	for m in $(basename $(notdir $(MODELS))); do $(UARTX) run 3600 "cd $(BOARD_DIR) && ./npu_tflite models/$$m.tflite logs/tflite_$$m.txt board $(NPU_RUNS) 16 2 1" || true; done
	$(MAKE) --no-print-directory board-get-logs

board-all: board-cpu board-npu

STB_COMMIT := 1da9ade1e66195252114f5da497f244704a6c58d
STB_SHA256 := dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020
STB := $(TP)/stb/stb_image.h
DEMO_LABELS := $(TF_SRC)/tensorflow/lite/java/demo/app/src/main/assets/labels_mobilenet_quant_v1_224.txt
IMG ?= $(TF_SRC)/tensorflow/examples/label_image/data/grace_hopper.jpg
DEMO_RUNS ?= 100
DEMO_WARMUP ?= 10
DEMO_BATCH ?= 16
DEMO_MODELS ?= person_detect mobilenet_v2_1.0_224_INT8 yolov3_tiny_int8_pruned_backbone_only
DEMO_APPS := npu_probe npu_demo npu_classify
DEMO_DIR := $(BOARD_DIR)/demo
DEMO_T0 := $(BLOG)/demo_t0
DEMO_T = [demo +$$(( $$(date +%s) - $$(cat $(DEMO_T0) 2>/dev/null || date +%s) ))s]
MBV2 := mobilenet_v2_1.0_224_INT8
SAMPLE_IMAGES := $(TF_SRC)/tensorflow/examples/label_image/data/grace_hopper.jpg $(TF_SRC)/tensorflow/examples/multibox_detector/data/surfers.jpg $(TF_SRC)/tensorflow/core/lib/jpeg/testdata/medium.jpg $(TF_SRC)/tensorflow/lite/experimental/acceleration/mini_benchmark/snow_4032_3024_3.jpg $(TF_SRC)/tensorflow/lite/experimental/acceleration/mini_benchmark/data/faces_in_painting_320_320_3.jpeg
DIFF_SEEDS ?= 20

$(STB):
	mkdir -p $(dir $@)
	curl -fsSL -o $@ https://raw.githubusercontent.com/nothings/stb/$(STB_COMMIT)/stb_image.h
	echo "$(STB_SHA256)  $@" | sha256sum -c

$(ARM_OBJ)/bench/npu_classify.o $(ARM_OBJ)/bench/xnn_diff.o $(ARM_OBJ)/bench/op_diff.o $(ARM_OBJ)/bench/img_eval.o $(ARM_OBJ)/bench/yolo_eval.o: $(STB)

.PHONY: demo-login demo-files demo-img demo-fpga demo-fpga-if-needed demo-run demo-classify demo demo-short demo-fast demo-record demo-image xnn-diff

demo-login: $(UARTCTL)
	@mkdir -p $(BSTAGE) $(BLOG)
	@[ -s $(DEMO_T0) ] && [ -n "$(DEMO_KEEP_T0)" ] || date +%s > $(DEMO_T0)
	@echo "$(DEMO_T) dang nhap board qua UART $(UART_PORT)"
	@$(MAKE) -s --no-print-directory board-login > $(BLOG)/demo_login.log 2>&1 || { cat $(BLOG)/demo_login.log; exit 1; }

demo-files: $(addprefix $(BUILD)/arm/,$(DEMO_APPS))
	@echo "$(DEMO_T) kiem tra va truyen file con thieu (file da co tren board thi bo qua, so sha256)"
	@for a in $(DEMO_APPS); do arm-linux-gnueabihf-strip -o $(BSTAGE)/$$a $(BUILD)/arm/$$a && gzip -9 -n -c $(BSTAGE)/$$a > $(BSTAGE)/$$a.gz || exit 1; done
	@for m in $(sort $(DEMO_MODELS) $(MBV2)); do gzip -9 -n -c models/$$m.tflite > $(BSTAGE)/$$m.tflite.gz || exit 1; done
	@cp $(DEMO_LABELS) $(BSTAGE)/labels.txt
	@for a in $(DEMO_APPS); do $(UARTX) put "$$(wslpath -w $(BSTAGE)/$$a.gz)" $(BOARD_DIR)/$$a.gz >> $(BLOG)/demo_put.log 2>&1 || exit 1; done
	@for m in $(sort $(DEMO_MODELS) $(MBV2)); do $(UARTX) put "$$(wslpath -w $(BSTAGE)/$$m.tflite.gz)" $(BOARD_DIR)/models/$$m.tflite.gz >> $(BLOG)/demo_put.log 2>&1 || exit 1; done
	@$(UARTX) run 10 "mkdir -p $(DEMO_DIR)" >> $(BLOG)/demo_put.log 2>&1
	@$(UARTX) put "$$(wslpath -w $(BSTAGE)/labels.txt)" $(DEMO_DIR)/labels.txt >> $(BLOG)/demo_put.log 2>&1
	@$(UARTX) run 120 "cd $(BOARD_DIR) && for a in $(DEMO_APPS); do gunzip -c \$$a.gz > \$$a && chmod +x \$$a || exit 1; done; for m in $(sort $(DEMO_MODELS) $(MBV2)); do [ models/\$$m.tflite -nt models/\$$m.tflite.gz ] || gunzip -c models/\$$m.tflite.gz > models/\$$m.tflite || exit 1; done" >> $(BLOG)/demo_put.log 2>&1

demo-img:
	@p='$(IMG)'; case "$$p" in *\\*|?:*) p=$$(wslpath -u "$$p" 2>/dev/null) || { echo "[demo] LOI: duong dan Windows khong hop le: $(IMG)"; exit 1; };; esac; \
	if [ ! -e "$$p" ]; then echo "[demo] LOI: khong tim thay file anh: $(IMG)"; exit 1; fi; \
	if [ ! -f "$$p" ]; then echo "[demo] LOI: khong phai file anh: $(IMG)"; exit 1; fi; \
	if [ ! -r "$$p" ] || [ ! -s "$$p" ]; then echo "[demo] LOI: file anh rong hoac khong doc duoc: $(IMG)"; exit 1; fi; \
	echo "$(DEMO_T) truyen anh $$(basename "$$p") ($$(stat -c %s "$$p") byte)"; \
	$(UARTX) run 10 "mkdir -p $(DEMO_DIR)" >> $(BLOG)/demo_put.log 2>&1; \
	$(UARTX) put "$$(wslpath -w "$$p")" $(DEMO_DIR)/image >> $(BLOG)/demo_put.log 2>&1 || { echo "[demo] LOI: truyen anh that bai, xem $(BLOG)/demo_put.log"; exit 1; }

demo-fpga:
	@echo "$(DEMO_T) nap FPGA qua JTAG, bat cau HPS-FPGA, kiem tra NPU"
	@$(MAKE) -s --no-print-directory board-fpga > $(BLOG)/demo_fpga.log 2>&1 || { tail -20 $(BLOG)/demo_fpga.log; exit 1; }
	@grep -E "ID |npu_probe" $(BLOG)/demo_fpga.log | tail -2

demo-fpga-if-needed:
	@if $(UARTX) run 30 "cd $(BOARD_DIR) && ./npu_probe logs/probe.txt" > $(BLOG)/demo_probe.log 2>&1; then echo "$(DEMO_T) NPU da san sang (FPGA da nap, ID NPU1), khong nap lai"; else $(MAKE) -s --no-print-directory demo-fpga DEMO_KEEP_T0=1; fi

demo-run:
	@echo "$(DEMO_T) CPU (XNNPACK 2 luong) va NPU (delegate): trung vi $(DEMO_RUNS) lan sau $(DEMO_WARMUP) lan bo, batch $(DEMO_BATCH)"
	@$(UARTX) run 7200 "( cd $(BOARD_DIR) && ./npu_demo logs/demo.txt $(DEMO_RUNS) $(DEMO_WARMUP) $(DEMO_BATCH) $(addprefix models/,$(addsuffix .tflite,$(DEMO_MODELS))) > logs/demo.out 2>&1; r=\$$?; grep -v -e '^INFO' -e '^$$' logs/demo.out; exit \$$r )"

demo-classify:
	@echo "$(DEMO_T) anh that qua MobileNetV2 tren CPU va NPU"
	@$(UARTX) run 600 "( cd $(BOARD_DIR) && ./npu_classify models/$(MBV2).tflite $(DEMO_DIR)/image $(DEMO_DIR)/labels.txt logs/classify.txt 20 3 > logs/classify.out 2>&1; r=\$$?; grep -v -e '^INFO' -e '^$$' logs/classify.out; exit \$$r )"
	@echo "$(DEMO_T) xong"

demo:
	@$(MAKE) -s --no-print-directory demo-login
	@$(MAKE) -s --no-print-directory demo-files demo-img demo-fpga demo-run demo-classify DEMO_KEEP_T0=1

demo-short:
	@$(MAKE) -s --no-print-directory demo DEMO_MODELS="person_detect $(MBV2)"

demo-fast:
	@$(MAKE) -s --no-print-directory demo DEMO_MODELS=$(MBV2) DEMO_RUNS=20 DEMO_WARMUP=3

demo-image:
	@$(MAKE) -s --no-print-directory demo-login
	@$(MAKE) -s --no-print-directory demo-img demo-files demo-fpga-if-needed demo-classify DEMO_KEEP_T0=1 DEMO_MODELS=$(MBV2)

demo-record:
	@mkdir -p demo
	@mkdir -p $(BLOG)
	@{ echo "Ket qua GHI TRUOC bang make demo-record luc $$(date '+%Y-%m-%d %H:%M:%S %z') tren board DE10-Standard, khong phai chay truc tiep."; $(MAKE) -s --no-print-directory demo; echo $$? > $(BLOG)/demo_rc; } 2>&1 | tee demo/demo_output.txt
	@exit $$(cat $(BLOG)/demo_rc)

xnn-diff: $(BUILD)/arm/xnn_diff $(UARTCTL)
	@mkdir -p $(BSTAGE)/img $(BLOG)
	@$(MAKE) -s --no-print-directory board-login > $(BLOG)/demo_login.log 2>&1
	@arm-linux-gnueabihf-strip -o $(BSTAGE)/xnn_diff $(BUILD)/arm/xnn_diff && gzip -9 -n -c $(BSTAGE)/xnn_diff > $(BSTAGE)/xnn_diff.gz
	@$(UARTX) put "$$(wslpath -w $(BSTAGE)/xnn_diff.gz)" $(BOARD_DIR)/xnn_diff.gz > $(BLOG)/xnn_put.log 2>&1
	@$(UARTX) run 10 "mkdir -p $(DEMO_DIR)/img" >> $(BLOG)/xnn_put.log 2>&1
	@for f in $(SAMPLE_IMAGES); do $(UARTX) put "$$(wslpath -w $$f)" $(DEMO_DIR)/img/$$(basename $$f) >> $(BLOG)/xnn_put.log 2>&1 || exit 1; done
	@cp $(DEMO_LABELS) $(BSTAGE)/labels.txt && $(UARTX) put "$$(wslpath -w $(BSTAGE)/labels.txt)" $(DEMO_DIR)/labels.txt >> $(BLOG)/xnn_put.log 2>&1
	@$(UARTX) run 60 "cd $(BOARD_DIR) && gunzip -c xnn_diff.gz > xnn_diff && chmod +x xnn_diff" >> $(BLOG)/xnn_put.log 2>&1
	@$(MAKE) -s --no-print-directory demo-fpga-if-needed DEMO_KEEP_T0=1
	@for m in $(DEMO_MODELS); do $(UARTX) run 3600 "cd $(BOARD_DIR) && ./xnn_diff logs/xnn_diff_$$m.txt $(DIFF_SEEDS) $(DEMO_DIR)/labels.txt models/$$m.tflite $(addprefix $(DEMO_DIR)/img/,$(notdir $(SAMPLE_IMAGES))) 2>&1 | grep -v '^INFO'" || exit 1; done

EVAL_DIR := $(BOARD_DIR)/eval
IMNET := $(TP)/data/imagenet-sample-images
IMNET_COMMIT := bc69043e2862758a1906c6a24a792bb28c6bb2ff
PERSON_DIR := $(TP)/data/person
TFLM_COMMIT := 57bd10c0305c00b8d2a7df3d6c84bb6bf5fd5703
EVAL_EVERY ?= 4
YOLO_PICK ?= 13
EVAL_APPS := npu_probe op_diff img_eval
ESTAGE := $(BSTAGE)/eval
YOLO := yolov3_tiny_int8_pruned_backbone_only
OPDIFF_INPUTS ?= rand:1001 $(EVAL_DIR)/samples/medium.jpg $(EVAL_DIR)/samples/grace_hopper.jpg

.PHONY: eval-data eval-put eval-ops eval-images eval-all logs-get

$(IMNET)/README.md:
	mkdir -p $(TP)/data
	git clone -q https://github.com/EliSchwartz/imagenet-sample-images.git $(IMNET)
	git -C $(IMNET) checkout -q $(IMNET_COMMIT)

$(PERSON_DIR)/%.bmp:
	mkdir -p $(dir $@)
	curl -fsSL -o $@ https://raw.githubusercontent.com/tensorflow/tflite-micro/$(TFLM_COMMIT)/tensorflow/lite/micro/examples/person_detection/testdata/$*.bmp

eval-data: $(IMNET)/README.md $(PERSON_DIR)/person.bmp $(PERSON_DIR)/no_person.bmp
	mkdir -p $(ESTAGE)/pack/imagenet $(ESTAGE)/pack/samples $(ESTAGE)/pack/person
	cd $(IMNET) && ls n*.JPEG | sort | awk 'NR%$(EVAL_EVERY)==1' > $(ESTAGE)/sel.txt
	cd $(IMNET) && cp $$(cat $(ESTAGE)/sel.txt) $(ESTAGE)/pack/imagenet/
	cp $(SAMPLE_IMAGES) $(ESTAGE)/pack/samples/
	cp $(PERSON_DIR)/person.bmp $(PERSON_DIR)/no_person.bmp $(ESTAGE)/pack/person/
	cd $(IMNET) && ls n*.JPEG | sort | awk '{i++} i%$(EVAL_EVERY)==1 {print "$(EVAL_DIR)/imagenet/" $$0, i}' > $(ESTAGE)/pack/list_imagenet.txt
	for f in $(notdir $(SAMPLE_IMAGES)); do echo "$(EVAL_DIR)/samples/$$f -1"; done > $(ESTAGE)/pack/list_samples.txt
	cat $(ESTAGE)/pack/list_imagenet.txt $(ESTAGE)/pack/list_samples.txt > $(ESTAGE)/pack/list_mbv2.txt
	{ echo "$(EVAL_DIR)/person/person.bmp 1"; echo "$(EVAL_DIR)/person/no_person.bmp 0"; awk '{print $$1, -1}' $(ESTAGE)/pack/list_mbv2.txt; } > $(ESTAGE)/pack/list_person.txt
	{ awk 'NR%$(YOLO_PICK)==1 {print $$1, -1}' $(ESTAGE)/pack/list_imagenet.txt; cat $(ESTAGE)/pack/list_samples.txt; } > $(ESTAGE)/pack/list_yolo.txt
	printf 'no_person\nperson\n' > $(ESTAGE)/pack/person_labels.txt
	cp $(DEMO_LABELS) $(ESTAGE)/pack/labels.txt
	tar -cf $(ESTAGE)/eval.tar -C $(ESTAGE)/pack .
	wc -l $(ESTAGE)/pack/list_*.txt
	du -b $(ESTAGE)/eval.tar

eval-put: eval-data $(addprefix $(BUILD)/arm/,$(EVAL_APPS)) board-login
	for a in $(EVAL_APPS); do arm-linux-gnueabihf-strip -o $(BSTAGE)/$$a $(BUILD)/arm/$$a && gzip -9 -n -c $(BSTAGE)/$$a > $(BSTAGE)/$$a.gz && $(UARTX) put "$$(wslpath -w $(BSTAGE)/$$a.gz)" $(BOARD_DIR)/$$a.gz || exit 1; done
	for m in $(DEMO_MODELS); do gzip -9 -n -c models/$$m.tflite > $(BSTAGE)/$$m.tflite.gz && $(UARTX) put "$$(wslpath -w $(BSTAGE)/$$m.tflite.gz)" $(BOARD_DIR)/models/$$m.tflite.gz || exit 1; done
	$(UARTX) run 30 "mkdir -p $(EVAL_DIR)"
	$(UARTX) put "$$(wslpath -w $(ESTAGE)/eval.tar)" $(EVAL_DIR)/eval.tar
	$(UARTX) run 300 "( cd $(BOARD_DIR) && for a in $(EVAL_APPS); do gunzip -c \$$a.gz > \$$a && chmod +x \$$a || exit 1; done; for m in $(DEMO_MODELS); do [ models/\$$m.tflite -nt models/\$$m.tflite.gz ] || gunzip -c models/\$$m.tflite.gz > models/\$$m.tflite || exit 1; done; cd $(EVAL_DIR) && tar -xf eval.tar && ls imagenet | wc -l )"
	$(MAKE) -s --no-print-directory demo-fpga-if-needed DEMO_KEEP_T0=1

logs-get: board-login
	mkdir -p $(ELOGS)
	for f in $(NAMES); do $(UARTX) get $(BOARD_DIR)/logs/$$f "$$(wslpath -w $(ELOGS)/$$f)" || exit 1; done

eval-ops: eval-put
	for m in $(DEMO_MODELS); do $(UARTX) run 14400 "( cd $(BOARD_DIR) && ./op_diff logs/op_diff_$$m.txt models/$$m.tflite $(OPDIFF_INPUTS) > /dev/null 2>&1; r=\$$?; tail -30 logs/op_diff_$$m.txt; exit \$$r )" || exit 1; done
	$(MAKE) --no-print-directory logs-get NAMES="$(addprefix op_diff_,$(addsuffix .txt,$(DEMO_MODELS)))"

eval-images: eval-put
	$(UARTX) run 14400 "( cd $(BOARD_DIR) && ./img_eval logs/img_eval_mbv2.txt models/$(MBV2).tflite $(EVAL_DIR)/labels.txt $(EVAL_DIR)/list_mbv2.txt > /dev/null 2>&1; r=\$$?; tail -16 logs/img_eval_mbv2.txt; exit \$$r )"
	$(UARTX) run 14400 "( cd $(BOARD_DIR) && ./img_eval logs/img_eval_person.txt models/person_detect.tflite $(EVAL_DIR)/person_labels.txt $(EVAL_DIR)/list_person.txt > /dev/null 2>&1; r=\$$?; tail -16 logs/img_eval_person.txt; exit \$$r )"
	$(UARTX) run 14400 "( cd $(BOARD_DIR) && ./img_eval logs/img_eval_yolo.txt models/$(YOLO).tflite - $(EVAL_DIR)/list_yolo.txt > /dev/null 2>&1; r=\$$?; tail -8 logs/img_eval_yolo.txt; exit \$$r )"
	$(MAKE) --no-print-directory logs-get NAMES="img_eval_mbv2.txt img_eval_person.txt img_eval_yolo.txt"

eval-all: eval-ops eval-images

TRY_MHZ ?= 105
TRY_SEED ?= 2
TRY_HOLD ?= ALL PATHS
TRY_TAG ?= $(TRY_MHZ)_s$(TRY_SEED)
TRY_ROOT ?= $(BUILD)/quartus
TRY_DIR := $(TRY_ROOT)/t$(TRY_TAG)
QLOGS := $(LOGS)/quartus

.PHONY: timing-try timing-summary power

timing-try:
	mkdir -p $(TRY_ROOT) $(QLOGS)
	[ -d $(TRY_DIR) ] || cp -a $(QBUILD)/npu_soc$(TRY_MHZ) $(TRY_DIR)
	grep -q "name SEED $(TRY_SEED)$$" $(TRY_DIR)/DE10_Standard_GHRD.qsf || printf '%s\n' '' 'set_global_assignment -name SEED $(TRY_SEED)' 'set_global_assignment -name OPTIMIZE_HOLD_TIMING "$(TRY_HOLD)"' 'set_global_assignment -name OPTIMIZE_MULTI_CORNER_TIMING ON' >> $(TRY_DIR)/DE10_Standard_GHRD.qsf
	cd $(TRY_DIR) && "$(QUARTUS_BIN)/quartus_sh.exe" --flow compile DE10_Standard_GHRD > quartus.log 2>&1; tail -3 $(TRY_DIR)/quartus.log
	@grep -q "Full Compilation was successful" $(TRY_DIR)/quartus.log || { mkdir -p $(QLOGS); grep -E "^Error|Processing (started|ended)|Elapsed|Peak virtual" $(TRY_DIR)/quartus.log > $(QLOGS)/timing_$(TRY_TAG)_FAILED.txt; echo "[timing-try] LOI: bien dich $(TRY_DIR) khong thanh cong, xem $(QLOGS)/timing_$(TRY_TAG)_FAILED.txt. Khong doc bao cao timing cu."; exit 1; }
	$(MAKE) --no-print-directory timing-summary SUM_DIR=$(TRY_DIR) SUM_OUT=$(QLOGS)/timing_$(TRY_TAG).txt

timing-summary:
	{ echo "project $(SUM_DIR)"; grep -E "set_global_assignment -name (SEED|OPTIMIZE_HOLD_TIMING|OPTIMIZE_MULTI_CORNER_TIMING)" $(SUM_DIR)/DE10_Standard_GHRD.qsf; grep -h "Elapsed time" $(SUM_DIR)/output_files/DE10_Standard_GHRD.fit.rpt | tail -1; for m in "Slow 1100mV 85C Model Setup Summary" "Slow 1100mV 85C Model Hold Summary" "Slow 1100mV 0C Model Setup Summary" "Slow 1100mV 0C Model Hold Summary" "Fast 1100mV 85C Model Setup Summary" "Fast 1100mV 85C Model Hold Summary" "Fast 1100mV 0C Model Setup Summary" "Fast 1100mV 0C Model Hold Summary"; do grep -A12 "^; $$m" $(SUM_DIR)/output_files/DE10_Standard_GHRD.sta.rpt | grep "pll_0" | sed "s/  */ /g; s/^/$$m: /"; done; grep -A6 "Slow 1100mV 85C Model Fmax Summary" $(SUM_DIR)/output_files/DE10_Standard_GHRD.sta.rpt | grep MHz; grep -c "Timing requirements not met" $(SUM_DIR)/output_files/DE10_Standard_GHRD.sta.rpt; } > $(SUM_OUT); cat $(SUM_OUT)

POW_DIR := $(BUILD)/quartus/npu_soc

power:
	mkdir -p $(BUILD)/quartus $(QLOGS)
	[ -d $(POW_DIR) ] || cp -a $(SOC) $(POW_DIR)
	cd $(POW_DIR) && "$(QUARTUS_BIN)/quartus_pow.exe" --use_vectorless_estimation=on --default_input_io_toggle_rate=12.5% DE10_Standard_GHRD > ../pow_run.log 2>&1; tail -4 ../pow_run.log
	cp $(POW_DIR)/output_files/DE10_Standard_GHRD.pow.summary $(QLOGS)/power.summary
	L=$$(grep -n "|npu_top:npu_0  " $(POW_DIR)/output_files/DE10_Standard_GHRD.pow.rpt | head -1 | cut -d: -f1); sed -n "$$L,\$$p" $(POW_DIR)/output_files/DE10_Standard_GHRD.pow.rpt | awk -F';' '{ n=$$2; p=index(n,"|"); if (NR==1) b=p; if (NR>1 && p<=b) exit; if (p==b || p==b+4) print n "|" $$3 "|" $$4 "|" $$6 }' | sed 's/  */ /g' > $(QLOGS)/power_npu.txt
	grep -E "^; +\|soc_system_hps_0:hps_0 |^; \|DE10_Standard_GHRD " $(POW_DIR)/output_files/DE10_Standard_GHRD.pow.rpt | awk -F';' '{print $$2 "|" $$3 "|" $$4 "|" $$6}' | sed 's/  */ /g' >> $(QLOGS)/power_npu.txt
	cat $(QLOGS)/power.summary $(QLOGS)/power_npu.txt

HINH := $(ROOT)/docs/hinh
FIT_RPT := $(SOC)/output_files/DE10_Standard_GHRD.fit.rpt
FIT_SUM := $(SOC)/output_files/DE10_Standard_GHRD.fit.summary
RTL_SV := $(wildcard rtl/*.sv)
WINQ := "$$(wslpath -w $(SOC))"
PSH := powershell.exe -NoProfile -Command
SHOT ?= man_hinh

VIEW_DIR := $(BUILD)/quartus/npu_soc

view-copy:
	mkdir -p $(BUILD)/quartus
	[ -d $(VIEW_DIR) ] || cp -a $(SOC) $(VIEW_DIR)

.PHONY: view-copy resources blockdiagram view-soc view-quartus view-rtl view-fit view-timing screenshot

$(BUILD)/bin/fit_report: tools/fit_report.cc
	mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -o $@ $<

$(BUILD)/bin/rtl_graph: tools/rtl_graph.cc
	mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -o $@ $<

resources: $(BUILD)/bin/fit_report
	mkdir -p $(QLOGS)
	$(BUILD)/bin/fit_report $(FIT_RPT) $(FIT_SUM) npu_top:npu_0 2 | tee $(QLOGS)/resources.md

blockdiagram: $(BUILD)/bin/rtl_graph
	mkdir -p $(HINH)
	$(BUILD)/bin/rtl_graph $(FIT_RPT) $(RTL_SV) > $(HINH)/so_do_rtl.dot
	for f in so_do_rtl he_thong luong_npu; do dot -Tsvg $(HINH)/$$f.dot -o $(HINH)/$$f.svg && dot -Tpng -Gdpi=140 $(HINH)/$$f.dot -o $(HINH)/$$f.png || exit 1; done
	ls -la $(HINH)/*.svg $(HINH)/*.png

view-soc: view-copy
	$(PSH) "Start-Process -FilePath '$$(wslpath -w $(QSYS_BIN)/qsys-edit.exe)' -ArgumentList 'soc_system.qsys' -WorkingDirectory '$$(wslpath -w $(VIEW_DIR))'"
	@echo "[view-soc] Platform Designer dang mo soc_system.qsys (mat 30-60 s). Chi xem, KHONG bam Save/Generate."

view-quartus: view-copy
	$(PSH) "Start-Process -FilePath '$$(wslpath -w $(QUARTUS_BIN)/quartus.exe)' -ArgumentList 'DE10_Standard_GHRD.qpf' -WorkingDirectory '$$(wslpath -w $(VIEW_DIR))'"
	@echo "[view-quartus] Quartus dang mo ban sao $(VIEW_DIR). Chi xem, khong bien dich lai trong cua so nay."

view-rtl: view-quartus
	@echo "[view-rtl] Quartus khong co tuy chon dong lenh mo thang RTL Viewer. Trong cua so Quartus vua mo:"
	@echo "  1. Tools > Netlist Viewers > RTL Viewer."
	@echo "  2. Double-click khoi u0 (soc_system) > npu_0 (npu_top) de xem npu_rd, npu_wr, npu_compute, npu_ppu, cac npu_ram_sdp."
	@echo "  3. Chip Planner: Tools > Chip Planner. Bam Layers > Floorplan (Assignments)."

view-fit: view-quartus
	@echo "[view-fit] Trong Quartus: Processing > Compilation Report > Fitter > Resource Section > Resource Utilization by Entity."
	@echo "  Ban van ban cua bao cao: $(FIT_RPT); bang tom tat bang 'make resources'."

view-timing: view-copy
	$(PSH) "Start-Process -FilePath '$$(wslpath -w $(QUARTUS_BIN)/quartus_staw.exe)' -ArgumentList 'DE10_Standard_GHRD' -WorkingDirectory '$$(wslpath -w $(VIEW_DIR))'"
	@echo "[view-timing] Timing Analyzer: Tasks > Update Timing Netlist, roi Reports > Datasheet > Report Fmax Summary."

WINCAP := $(BUILD)/win/wincap.exe
WAIT_MS ?= 2000

$(WINCAP): tools/wincap.cc
	mkdir -p $(dir $@)
	x86_64-w64-mingw32-g++ -std=c++17 -O2 -static -o $@ $< -lgdiplus -lgdi32 -luser32 -lole32

screenshot: $(WINCAP)
	@[ -n "$(WIN)" ] || { echo "[screenshot] can WIN=<mot phan tieu de cua so>, vi du WIN=ModelSim. Chi chup dung cua so do, khong chup ca man hinh."; exit 1; }
	mkdir -p $(HINH)
	$(WINCAP) "$(WIN)" "$$(wslpath -w $(HINH))\\$(SHOT).png" $(WAIT_MS)
	ls -la $(HINH)/$(SHOT).png

VL_WAVE := $(BUILD)/vl_wave
WAVE := $(BUILD)/wave
WAVE_LAYER ?= 2
WAVE_MODEL ?= models/person_detect.tflite

.PHONY: wave wave-view

$(VL_WAVE)/Vnpu_top__ALL.a: $(RTL_SRC) $(GEN)/npu_isa.svh
	verilator $(VL_FLAGS) --trace-fst --top-module npu_top -Mdir $(VL_WAVE) $(GEN)/npu_isa.svh $(RTL_SRC)

$(OBJ)/wave/%.o: tb/%.cc $(VL_WAVE)/Vnpu_top__ALL.a | gen $(TFL_X86)/libtensorflow-lite.a
	mkdir -p $(dir $@)
	$(CXX) $(SWCXXFLAGS) -I$(VL_WAVE) -I$(VL_ROOT)/include -I$(VL_ROOT)/include/vltstd -MMD -c -o $@ $<

$(BUILD)/bin/wave_test: $(OBJ)/wave/wave_test.o $(OBJ)/wave/rtl_backend.o $(NPUCC_OBJ) $(VL_WAVE)/Vnpu_top__ALL.a
	mkdir -p $(dir $@)
	$(CXX) -o $@ $^ $(VL_WAVE)/libverilated.a $(TFL_LIBS) -latomic -lz

wave: $(BUILD)/bin/wave_test
	mkdir -p $(WAVE)
	$(BUILD)/bin/wave_test $(WAVE_MODEL) $(WAVE)/conv0.fst $(WAVE) $(WAVE_LAYER) | tee $(WAVE)/wave_test.txt
	ls -la $(WAVE)

wave-view: wave
	gtkwave $(WAVE)/conv0.fst tb/conv0.gtkw > $(WAVE)/gtkwave.log 2>&1 &
	@echo "[wave-view] GTKWave mo qua WSLg. Neu khong thay cua so: xem $(WAVE)/gtkwave.log; hoac mo $(WAVE)/conv0.fst bang GTKWave ban Windows."

MSIM_BIN ?= $(QUARTUS_BIN)/../../modelsim_ase/win32aloem
MSIM := $(BUILD)/modelsim

.PHONY: wave-modelsim wave-modelsim-gui

$(MSIM)/tb_params.svh: $(WAVE)/tb_params.svh
	mkdir -p $(MSIM)
	cp $(WAVE)/mem.hex $(WAVE)/expect.hex $(WAVE)/tb_params.svh $(MSIM)/

$(WAVE)/tb_params.svh:
	$(MAKE) wave

wave-modelsim: $(MSIM)/tb_params.svh
	mkdir -p $(PLOGS)
	cp $(GEN)/npu_isa.svh $(RTL_SRC) tb/tb_npu.sv tb/wave.do $(MSIM)/
	cd $(MSIM) && rm -rf work && "$(MSIM_BIN)/vlib.exe" work > vlog.txt 2>&1
	cd $(MSIM) && "$(MSIM_BIN)/vlog.exe" -sv +incdir+. npu_isa.svh $(notdir $(RTL_SRC)) tb_npu.sv >> vlog.txt 2>&1 || { cat $(MSIM)/vlog.txt; exit 1; }
	cd $(MSIM) && /usr/bin/time -f "wall %e s" "$(MSIM_BIN)/vsim.exe" -c -voptargs=+acc -wlf tb_npu.wlf -do "log -r /*; run -all; quit -f" work.tb_npu > vsim.txt 2>&1; tail -1 vsim.txt
	grep -E "tb_npu|Errors|Warning: \(vsim-" $(MSIM)/vsim.txt | tee $(PLOGS)/modelsim_tb_npu.txt
	cat $(WAVE)/wave_test.txt >> $(PLOGS)/modelsim_tb_npu.txt
	grep -q "tb_npu PASS" $(MSIM)/vsim.txt

wave-modelsim-gui:
	@[ -f $(MSIM)/tb_npu.wlf ] || $(MAKE) wave-modelsim
	cd $(MSIM) && $(PSH) "Start-Process -FilePath '$$(wslpath -w $(MSIM_BIN)/vsim.exe)' -ArgumentList '-view tb_npu.wlf -do wave.do' -WorkingDirectory '$$(wslpath -w $(MSIM))'"
	@echo "[wave-modelsim-gui] ModelSim mo file song $(MSIM)/tb_npu.wlf voi tb/wave.do."

WT := TOP.npu_top
WSVG_FULL := "$(WT).seq=seq (sequencer):q" "$(WT).pc=pc:u" "$(WT).opc=opc (lệnh đầu hàng):o" "$(WT).ins_pop=ins_pop" "$(WT).rm_read=rm_read" "$(WT).rm_readdatavalid=rm_readdatavalid" "$(WT).wm_write=wm_write" "$(WT).wm_writeresponsevalid=wm_writeresponse" "$(WT).ld_done=ld_done" "$(WT).st_done=st_done" "$(WT).c_start=c_start" "$(WT).u_compute.state=compute.state:s" "$(WT).u_compute.u_mac.in_valid=mac.in_valid" "$(WT).c_acc_wr_en=acc_wr_en" "$(WT).c_done=c_done" "$(WT).fin_req=fin_req (FINALIZE)" "$(WT).ppu_busy=ppu_busy" "$(WT).p_o_wr_en=PPU ghi SRAM O" "$(WT).done_flag=done_flag" "$(WT).halted_flag=halted_flag"
WSVG_ZOOM := "$(WT).clk=clk" "$(WT).opc=opc:o" "$(WT).c_start=c_start" "$(WT).u_compute.state=compute.state:s" "$(WT).c_a_rd_en=SRAM A đọc" "$(WT).c_w_rd_en=SRAM W đọc" "$(WT).u_compute.u_mac.in_valid=mac.in_valid" "$(WT).u_compute.u_mac.out_valid=mac.out_valid" "$(WT).c_acc_wr_en=acc_wr_en" "$(WT).rm_read=rm_read" "$(WT).rm_address=rm_address:x" "$(WT).rm_burstcount=rm_burstcount:u" "$(WT).rm_readdatavalid=rm_readdatavalid" "$(WT).ld_done=ld_done" "$(WT).ppu_busy=ppu_busy"

.PHONY: wave-svg

$(BUILD)/bin/wave_svg: tools/wave_svg.cc
	mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -o $@ $<

wave-svg: $(BUILD)/bin/wave_svg
	[ -f $(WAVE)/conv0.fst ] || $(MAKE) wave
	fst2vcd $(WAVE)/conv0.fst > $(WAVE)/conv0.vcd 2>/dev/null
	$(BUILD)/bin/wave_svg $(WAVE)/conv0.vcd $(HINH)/song_conv_toan_lop.svg 0 67300 "CONV_2D lớp 2 của person_detect trên RTL: toàn bộ 6698 chu kỳ" $(WSVG_FULL) @mark=$(WT).c_start
	$(BUILD)/bin/wave_svg $(WAVE)/conv0.vcd $(HINH)/song_conv_zoom.svg 6290 6790 "Phóng to 500 ns từ lệnh CONV đầu tiên: SETUP → LOAD0 → RUN (lưới 50 ns = 5 chu kỳ)" $(WSVG_ZOOM) @mark=$(WT).c_start
	for f in song_conv_toan_lop song_conv_zoom; do rsvg-convert -b white $(HINH)/$$f.svg -o $(HINH)/$$f.png || exit 1; done
	ls -la $(HINH)/song_conv_*

CHART := $(BUILD)/bin/chart_svg
RIGOR_LOGS := $(foreach m,$(DEMO_MODELS),$(ELOGS)/rigor_$(m).txt)

.PHONY: charts

$(CHART): tools/chart_svg.cc
	mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -Wall -o $@ $<

charts: $(CHART)
	mkdir -p $(HINH)
	$(CHART) resources $(LOGS)/quartus/resources.md $(HINH)/bd_tai_nguyen.svg
	$(CHART) power $(LOGS)/quartus/power_npu.txt $(HINH)/bd_cong_suat.svg
	if ls $(RIGOR_LOGS) >/dev/null 2>&1; then $(CHART) latency $(HINH)/bd_do_tre.svg $(RIGOR_LOGS); else echo "BO QUA bd_do_tre: chua co logs/danh_gia/rigor_*.txt (make eval-rigor)"; fi
	for m in $(DEMO_MODELS); do if [ -f $(ELOGS)/layer_prof_$$m.txt ]; then $(CHART) layers $(ELOGS)/layer_prof_$$m.txt $(HINH)/bd_tung_lop_$$m.svg || exit 1; else echo "BO QUA layer $$m: chua co logs/danh_gia/layer_prof_$$m.txt (make eval-layers)"; fi; done
	if [ -f $(ELOGS)/img_eval_mbv2.txt ]; then $(CHART) accuracy $(ELOGS)/img_eval_mbv2.txt $(HINH)/bd_do_chinh_xac.svg; else echo "BO QUA bd_do_chinh_xac: chua co logs/danh_gia/img_eval_mbv2.txt (make eval-images)"; fi
	if [ -f demo/demo_output.txt ]; then $(CHART) throughput demo/demo_output.txt $(HINH)/bd_thong_luong.svg; else echo "BO QUA bd_thong_luong: chua co demo/demo_output.txt (make demo-record)"; fi
	for f in $(HINH)/bd_*.svg; do rsvg-convert -b white $$f -o $${f%.svg}.png || exit 1; done
	ls -la $(HINH)/bd_*

SNIPPET := $(TOOLS)/snippet
SNIPDIR := $(ROOT)/baocao/doan_ma

.PHONY: snippets

$(SNIPPET): tools/snippet.cc
	mkdir -p $(TOOLS)
	$(CXX) $(HOSTCXXFLAGS) -o $@ $<

snippets: $(SNIPPET)
	rm -rf $(SNIPDIR)
	mkdir -p $(SNIPDIR)
	$(SNIPPET) $(ROOT) $(ROOT)/baocao/doan_ma.list $(SNIPDIR)

KIEMSO := $(TOOLS)/kiem_so
.PHONY: kiem-so-lieu
$(KIEMSO): tools/kiem_so.cc
	mkdir -p $(TOOLS)
	$(CXX) $(HOSTCXXFLAGS) -o $@ $<
kiem-so-lieu: $(KIEMSO)
	$(KIEMSO) $(ROOT) $(LOGS) $(ROOT)/baocao/nguon_so_lieu.list $(ROOT)/baocao/nguon_so_lieu.md

REPORT := $(ROOT)/baocao/BaoCao_NPU.docx
RSTAGE := $(BUILD)/report
REPORT_PDF := $(RSTAGE)/BaoCao_NPU.pdf
REPORT_SRC := $(addprefix $(ROOT)/baocao/,bia.md mo_dau.md chuong1.md chuong2.md chuong3.md chuong4.md ket_luan.md tai_lieu.md phu_luc.md)
MAUWORD := $(TOOLS)/mau_word
GHEP := $(TOOLS)/ghep
SUADOCX := $(TOOLS)/sua_docx
$(SUADOCX): tools/sua_docx.cc
	mkdir -p $(TOOLS)
	$(CXX) $(HOSTCXXFLAGS) -o $@ $<
REF_DOCX := $(RSTAGE)/reference.docx

.PHONY: report report-pdf
$(MAUWORD): tools/mau_word.cc
	mkdir -p $(TOOLS)
	$(CXX) $(HOSTCXXFLAGS) -o $@ $<
$(GHEP): tools/ghep.cc
	mkdir -p $(TOOLS)
	$(CXX) $(HOSTCXXFLAGS) -o $@ $<
$(REF_DOCX): $(MAUWORD)
	rm -rf $(RSTAGE)/mau && mkdir -p $(RSTAGE)/mau
	pandoc -o $(RSTAGE)/mau_goc.docx --print-default-data-file reference.docx
	cd $(RSTAGE)/mau && unzip -q ../mau_goc.docx
	$(MAUWORD) $(RSTAGE)/mau
	rm -f $@
	cd $(RSTAGE)/mau && zip -q -X $@ '[Content_Types].xml' && zip -q -X -r $@ _rels docProps word
report: snippets $(GHEP) $(SUADOCX) $(REF_DOCX)
	$(GHEP) $(SNIPDIR) $(RSTAGE)/bao_cao.md $(REPORT_SRC)
	cd $(ROOT)/baocao && pandoc $(RSTAGE)/bao_cao.md -f markdown -t docx --reference-doc=$(REF_DOCX) --highlight-style=monochrome --resource-path=$(ROOT)/baocao -o $(RSTAGE)/tho.docx
	rm -rf $(RSTAGE)/docx && mkdir -p $(RSTAGE)/docx && cd $(RSTAGE)/docx && unzip -q ../tho.docx
	$(SUADOCX) $(RSTAGE)/docx/word/document.xml
	rm -f $(REPORT)
	cd $(RSTAGE)/docx && zip -q -X $(REPORT) "[Content_Types].xml" && zip -q -X -r $(REPORT) . -x "[Content_Types].xml"
	ls -la $(REPORT)
report-pdf: report
	mkdir -p $(RSTAGE)/fonts
	printf '<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig><include ignore_missing="yes">/etc/fonts/fonts.conf</include><dir>/mnt/c/Windows/Fonts</dir><cachedir>$(RSTAGE)/fonts</cachedir></fontconfig>\n' > $(RSTAGE)/fonts/fonts.conf
	FONTCONFIG_FILE=$(RSTAGE)/fonts/fonts.conf HOME=$(RSTAGE) soffice --headless --convert-to pdf --outdir $(RSTAGE) $(REPORT)
	ls -la $(REPORT_PDF)

MEAS_APPS := npu_probe rigor layer_prof yolo_eval
MEAS_RUNS ?= 100
LAYER_RUNS ?= 20
BOOT_RUNS ?= 3

.PHONY: meas-put eval-layers eval-rigor eval-yolo board-temp boot-time meas-all

meas-put: $(addprefix $(BUILD)/arm/,$(MEAS_APPS)) board-login
	mkdir -p $(BSTAGE)
	for a in $(MEAS_APPS); do arm-linux-gnueabihf-strip -o $(BSTAGE)/$$a $(BUILD)/arm/$$a && gzip -9 -n -c $(BSTAGE)/$$a > $(BSTAGE)/$$a.gz && $(UARTX) put "$$(wslpath -w $(BSTAGE)/$$a.gz)" $(BOARD_DIR)/$$a.gz || exit 1; done
	for m in $(DEMO_MODELS); do gzip -9 -n -c models/$$m.tflite > $(BSTAGE)/$$m.tflite.gz && $(UARTX) put "$$(wslpath -w $(BSTAGE)/$$m.tflite.gz)" $(BOARD_DIR)/models/$$m.tflite.gz || exit 1; done
	$(UARTX) run 300 "( cd $(BOARD_DIR) && for a in $(MEAS_APPS); do gunzip -c \$$a.gz > \$$a && chmod +x \$$a || exit 1; done; for m in $(DEMO_MODELS); do [ models/\$$m.tflite -nt models/\$$m.tflite.gz ] || gunzip -c models/\$$m.tflite.gz > models/\$$m.tflite || exit 1; done )"
	$(MAKE) -s --no-print-directory demo-fpga-if-needed DEMO_KEEP_T0=1

eval-layers: meas-put
	for m in $(DEMO_MODELS); do $(UARTX) run 7200 "( cd $(BOARD_DIR) && ./layer_prof models/$$m.tflite logs/layer_prof_$$m.txt board $(LAYER_RUNS) 2 > /dev/null 2>&1; r=\$$?; tail -4 logs/layer_prof_$$m.txt; exit \$$r )" || exit 1; done
	$(MAKE) --no-print-directory logs-get NAMES="$(addprefix layer_prof_,$(addsuffix .txt,$(DEMO_MODELS)))"

eval-rigor: meas-put
	for m in $(DEMO_MODELS); do $(UARTX) run 7200 "( cd $(BOARD_DIR) && (top -b -d 1 > logs/top_$$m.txt 2>&1 &) ; ./rigor models/$$m.tflite logs/rigor_$$m.txt $(MEAS_RUNS) 2 > /dev/null 2>&1; r=\$$?; kill \$$(ps -o pid,args | awk '\$$2==\"top\" {print \$$1}') 2>/dev/null; tail -14 logs/rigor_$$m.txt; exit \$$r )" || exit 1; done
	$(MAKE) --no-print-directory logs-get NAMES="$(addprefix rigor_,$(addsuffix .txt,$(DEMO_MODELS))) $(addprefix top_,$(addsuffix .txt,$(DEMO_MODELS)))"

board-temp: board-login
	$(UARTX) run 60 "( cd $(BOARD_DIR) && { date; uname -a; echo '--- /sys/class/thermal'; ls -la /sys/class/thermal 2>&1; for z in /sys/class/thermal/thermal_zone*; do [ -e \$$z ] && echo \$$z \$$(cat \$$z/type 2>&1) \$$(cat \$$z/temp 2>&1); done; echo '--- /sys/class/hwmon'; ls -la /sys/class/hwmon 2>&1; for h in /sys/class/hwmon/hwmon*; do [ -e \$$h ] && echo \$$h \$$(cat \$$h/name 2>&1) \$$(cat \$$h/temp*_input 2>&1); done; echo '--- iio'; ls /sys/bus/iio/devices 2>&1; echo '--- kernel config'; zcat /proc/config.gz 2>/dev/null | grep -E 'CONFIG_(THERMAL|HWMON|SENSORS_[A-Z0-9_]*|ALTERA[A-Z_]*TEMP[A-Z_]*)=' || echo no /proc/config.gz; echo '--- i2c'; ls /sys/bus/i2c/devices 2>&1; for d in /sys/bus/i2c/devices/*; do [ -e \$$d/name ] && echo \$$d \$$(cat \$$d/name); done; } > logs/temp.txt 2>&1; cat logs/temp.txt )"
	$(MAKE) --no-print-directory logs-get NAMES="temp.txt"

REPEAT_N ?= 3
REPEAT_TARGETS ?= demo-fast demo-image demo
REPEAT_IMG ?= third_party/tensorflow-2.18.1/tensorflow/core/lib/jpeg/testdata/medium.jpg
REPEAT_KEYS := -e '^bytes:' -e 'identical' -e 'PASS' -e 'FAIL' -e 'output bytes' -e 'differ' -e 'LOI'

.PHONY: repeat-runs board-finish

repeat-runs:
	mkdir -p $(LOGS)/lap_lai
	for t in $(REPEAT_TARGETS); do for i in $$(seq 1 $(REPEAT_N)); do /usr/bin/time -f "wall $$t lan $$i %e s" $(MAKE) -s --no-print-directory $$t IMG=$(REPEAT_IMG) > $(LOGS)/lap_lai/$$t.$$i.txt 2>&1; echo "$$t lan $$i rc=$$?" | tee -a $(LOGS)/lap_lai/$$t.$$i.txt; grep $(REPEAT_KEYS) $(LOGS)/lap_lai/$$t.$$i.txt | grep -v -e 'wall ' -e 'ms' > $(LOGS)/lap_lai/$$t.$$i.keys; done; for i in $$(seq 2 $(REPEAT_N)); do if cmp -s $(LOGS)/lap_lai/$$t.1.keys $(LOGS)/lap_lai/$$t.$$i.keys; then echo "$$t: lan $$i GIONG lan 1"; else echo "$$t: lan $$i KHAC lan 1"; diff $(LOGS)/lap_lai/$$t.1.keys $(LOGS)/lap_lai/$$t.$$i.keys; fi; done; done | tee $(LOGS)/lap_lai/tong_ket.txt

board-finish:
	$(MAKE) --no-print-directory boot-time
	$(MAKE) --no-print-directory repeat-runs
	$(MAKE) --no-print-directory demo-record
	$(MAKE) --no-print-directory hang-test
	$(MAKE) --no-print-directory charts report

HANG_FORCED_MS ?= 0.05

.PHONY: hang-test

hang-test: $(BUILD)/arm/hang_test board-login
	mkdir -p $(BSTAGE)
	arm-linux-gnueabihf-strip -o $(BSTAGE)/hang_test $(BUILD)/arm/hang_test && gzip -9 -n -c $(BSTAGE)/hang_test > $(BSTAGE)/hang_test.gz
	$(UARTX) put "$$(wslpath -w $(BSTAGE)/hang_test.gz)" $(BOARD_DIR)/hang_test.gz
	$(UARTX) run 60 "( cd $(BOARD_DIR) && gunzip -c hang_test.gz > hang_test && chmod +x hang_test && rm -f logs/hang_test_after_reload.txt )"
	$(MAKE) -s --no-print-directory demo-fpga-if-needed
	r=0; $(UARTX) run 600 "( cd $(BOARD_DIR) && ./hang_test logs/hang_test.txt models/person_detect.tflite $(HANG_FORCED_MS) 5 > /dev/null 2>&1; r=\$$?; cat logs/hang_test.txt; exit \$$r )" || r=$$?; names=hang_test.txt; if [ $$r -eq 4 ]; then echo "[hang-test] NPU khong tu phuc hoi sau SOFT_RESET: nap lai FPGA roi chay lai"; names="hang_test.txt hang_test_after_reload.txt"; $(MAKE) -s --no-print-directory demo-fpga && r=0 && $(UARTX) run 600 "( cd $(BOARD_DIR) && ./hang_test logs/hang_test_after_reload.txt models/person_detect.tflite 0 5 > /dev/null 2>&1; r=\$$?; cat logs/hang_test_after_reload.txt; exit \$$r )" || r=$$?; fi; $(MAKE) --no-print-directory logs-get NAMES="$$names"; exit $$r

boot-time: board-login
	$(MAKE) -s --no-print-directory demo-files
	mkdir -p $(LOGS)/khoi_dong
	for i in $$(seq 1 $(BOOT_RUNS)); do echo "[boot-time] lan $$i: $$(date -u '+%F %T') UTC (gio may host)" | tee $(LOGS)/khoi_dong/boot_$$i.txt; $(UARTX) boottime 240 115200 | tee -a $(LOGS)/khoi_dong/boot_$$i.txt; rc=$$?; $(UARTW) 115200 $(ULOG) login 60 >> $(LOGS)/khoi_dong/boot_$$i.txt 2>&1 && $(UARTW) 115200 $(ULOG) setbaud $(UART_BAUD) >> $(LOGS)/khoi_dong/boot_$$i.txt 2>&1 || exit 1; $(UARTX) run 30 "cat /proc/uptime; cat /sys/class/fpga/fpga0/status 2>/dev/null; cat /sys/class/fpga_manager/fpga0/state 2>/dev/null; cat /sys/class/fpga-bridge/*/state 2>/dev/null; true" >> $(LOGS)/khoi_dong/boot_$$i.txt 2>&1; if $(UARTX) run 30 "cd $(BOARD_DIR) && ./npu_probe logs/probe.txt" >> $(LOGS)/khoi_dong/boot_$$i.txt 2>&1; then echo "sau boot: NPU tra loi ngay, khong can nap lai FPGA" | tee -a $(LOGS)/khoi_dong/boot_$$i.txt; else echo "sau boot: NPU khong tra loi (FPGA/cau chua san sang), nap lai qua JTAG" | tee -a $(LOGS)/khoi_dong/boot_$$i.txt; $(MAKE) -s --no-print-directory demo-fpga 2>&1 | tee -a $(LOGS)/khoi_dong/boot_$$i.txt; grep -q "npu_probe PASS" $(LOGS)/khoi_dong/boot_$$i.txt || exit 1; fi; done
	grep -hE "phases|power-on|Starting kernel|login prompt|sau boot" $(LOGS)/khoi_dong/boot_*.txt

eval-yolo: meas-put
	$(UARTX) run 14400 "( cd $(BOARD_DIR) && ./yolo_eval logs/yolo_eval.txt models/$(YOLO).tflite $(EVAL_DIR)/list_yolo.txt > /dev/null 2>&1; r=\$$?; tail -4 logs/yolo_eval.txt; exit \$$r )"
	$(MAKE) --no-print-directory logs-get NAMES="yolo_eval.txt"

meas-all: eval-layers eval-rigor eval-yolo board-temp boot-time

.PHONY: versions

versions:
	mkdir -p $(PLOGS)
	{ echo "QUARTUS_BIN $(QUARTUS_BIN)"; "$(QUARTUS_BIN)/quartus_sh.exe" --version | tr -d '\r' | grep -E "Version|Quartus"; echo "QSYS_BIN $(QSYS_BIN)"; echo "MSIM_BIN $(MSIM_BIN)"; "$(MSIM_BIN)/vsim.exe" -version | tr -d '\r'; echo "verilator: $$(verilator --version)"; echo "g++ host: $$(g++ --version | head -1)"; echo "g++ ARM: $$(arm-linux-gnueabihf-g++ --version | head -1)"; echo "g++ mingw: $$(x86_64-w64-mingw32-g++ --version | head -1)"; echo "gtkwave: $$(gtkwave --version 2>&1 | head -1)"; echo "graphviz: $$(dot -V 2>&1)"; echo "gnuplot: $$(gnuplot --version)"; echo "pandoc: $$(pandoc --version | head -1)"; echo "rsvg-convert: $$(rsvg-convert --version)"; echo "TFLite: $$(ls -d third_party/tensorflow-* | xargs -n1 basename)"; } 2>&1 | tee $(PLOGS)/tool_versions.txt

.PHONY: all

all: third_party models tools gen tflite_x86 tflite_arm arm $(UARTCTL) check-nocomment test-golden test-npusim test-rtl
	@echo "[all] xong: thu vien, chuong trinh ARM, uartctl, kiem chung PC deu dat. Tiep theo: make soc (neu sua RTL), roi make demo-fast"
