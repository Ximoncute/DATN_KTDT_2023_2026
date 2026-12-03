#include "npu_delegate.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <set>

#include "tensorflow/lite/delegates/utils/simple_delegate.h"

namespace npu {

static double ms_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void prepare_delegate_context(DelegateContext &dc, const Model &model, const Compiled &comp, Backend &backend, Ddr &ddr) {
  dc.model = &model;
  dc.comp = &comp;
  dc.backend = &backend;
  dc.ddr = &ddr;
  dc.op_step.assign(model.ops.size(), -1);
  for (size_t s = 0; s < comp.steps.size(); ++s) {
    if (!comp.steps[s].npu) continue;
    for (int li : comp.steps[s].layers)
      for (int op : comp.layers[li].ops) dc.op_step[op] = (int)s;
  }
  ddr.base = comp.ddr_base;
  ddr.load(comp.image);
}

namespace {

class NpuKernel : public tflite::SimpleDelegateKernelInterface {
 public:
  explicit NpuKernel(DelegateContext *dc) : dc_(dc) {}

  TfLiteStatus Init(TfLiteContext *context, const TfLiteDelegateParams *params) override {
    std::set<int> nodes(params->nodes_to_replace->data, params->nodes_to_replace->data + params->nodes_to_replace->size);
    std::set<int> steps;
    for (int n : nodes) {
      if (n < 0 || n >= (int)dc_->op_step.size() || dc_->op_step[n] < 0) return fail(context, "node not mapped to an NPU step");
      steps.insert(dc_->op_step[n]);
    }
    std::set<int> covered;
    for (int s : steps)
      for (int li : dc_->comp->steps[s].layers)
        for (int op : dc_->comp->layers[li].ops) covered.insert(op);
    if (covered != nodes) return fail(context, "delegate partition does not match compiled NPU steps");
    steps_.assign(steps.begin(), steps.end());
    for (int i = 0; i < params->input_tensors->size; ++i) {
      const int t = params->input_tensors->data[i];
      if (t < 0 || context->tensors[t].allocation_type == kTfLiteMmapRo) continue;
      if (!dc_->comp->npu_tensor[t] || !dc_->comp->place[t].valid) return fail(context, "partition input without DDR placement");
      inputs_.push_back(t);
      graph_input_.push_back(std::find(dc_->model->inputs.begin(), dc_->model->inputs.end(), t) != dc_->model->inputs.end());
      bool by_npu = false;
      for (size_t k = 0; k < dc_->model->ops.size(); ++k)
        if (!dc_->model->ops[k].outputs.empty() && dc_->model->ops[k].outputs[0] == t && dc_->op_step[k] >= 0) by_npu = true;
      resident_.push_back(by_npu);
    }
    for (int i = 0; i < params->output_tensors->size; ++i) {
      const int t = params->output_tensors->data[i];
      if (!dc_->comp->npu_tensor[t] || !dc_->comp->place[t].valid) return fail(context, "partition output without DDR placement");
      bool cpu_reads = std::find(dc_->model->outputs.begin(), dc_->model->outputs.end(), t) != dc_->model->outputs.end();
      for (size_t k = 0; k < dc_->model->ops.size(); ++k)
        if (dc_->op_step[k] < 0 && std::find(dc_->model->ops[k].inputs.begin(), dc_->model->ops[k].inputs.end(), t) != dc_->model->ops[k].inputs.end()) cpu_reads = true;
      if (cpu_reads) outputs_.push_back(t);
    }
    dc_->partitions++;
    dc_->delegated_ops += (int)nodes.size();
    return kTfLiteOk;
  }

  TfLiteStatus Prepare(TfLiteContext *, TfLiteNode *) override { return kTfLiteOk; }

  TfLiteStatus Eval(TfLiteContext *context, TfLiteNode *) override {
    double t0 = ms_now();
    for (size_t i = 0; i < inputs_.size(); ++i) {
      const int t = inputs_[i];
      if (resident_[i]) continue;
      const int8_t *src = context->tensors[t].data.int8;
      if (!(primed_ && graph_input_[i] && write_tensor_narrow(*dc_->ddr, dc_->comp->place[t], src))) write_tensor_dense(*dc_->ddr, dc_->comp->place[t], src);
    }
    primed_ = true;
    double t1 = ms_now();
    for (int s : steps_) {
      std::string err;
      const Step &st = dc_->comp->steps[s];
      if (!dc_->backend->run_program(*dc_->ddr, st.prog_addr, st.instr_count, err)) return fail(context, err);
      dc_->stats.programs++;
    }
    double t2 = ms_now();
    for (int t : outputs_) read_tensor_dense(*dc_->ddr, dc_->comp->place[t], context->tensors[t].data.int8);
    double t3 = ms_now();
    dc_->stats.evals++;
    dc_->stats.write_ms += t1 - t0;
    dc_->stats.run_ms += t2 - t1;
    dc_->stats.read_ms += t3 - t2;
    return kTfLiteOk;
  }

 private:
  TfLiteStatus fail(TfLiteContext *context, const std::string &msg) {
    dc_->error = msg;
    TF_LITE_KERNEL_LOG(context, "npu delegate: %s", msg.c_str());
    return kTfLiteError;
  }

  DelegateContext *dc_;
  std::vector<int> steps_;
  std::vector<int> inputs_;
  std::vector<bool> graph_input_;
  std::vector<bool> resident_;
  bool primed_ = false;
  std::vector<int> outputs_;
};

class NpuDelegate : public tflite::SimpleDelegateInterface {
 public:
  explicit NpuDelegate(DelegateContext *dc) : dc_(dc) {}

  bool IsNodeSupportedByDelegate(const TfLiteRegistration *, const TfLiteNode *node, TfLiteContext *context) const override {
    TfLiteIntArray *plan = nullptr;
    if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) return false;
    for (int i = 0; i < plan->size; ++i) {
      TfLiteNode *n = nullptr;
      TfLiteRegistration *r = nullptr;
      if (context->GetNodeAndRegistration(context, plan->data[i], &n, &r) != kTfLiteOk) continue;
      if (n == node) {
        const int idx = plan->data[i];
        return idx >= 0 && idx < (int)dc_->op_step.size() && dc_->op_step[idx] >= 0;
      }
    }
    return false;
  }

  TfLiteStatus Initialize(TfLiteContext *) override { return kTfLiteOk; }
  const char *Name() const override { return "npu_datn"; }
  std::unique_ptr<tflite::SimpleDelegateKernelInterface> CreateDelegateKernelInterface() override { return std::make_unique<NpuKernel>(dc_); }
  tflite::SimpleDelegateInterface::Options DelegateOptions() const override { return tflite::SimpleDelegateInterface::Options(); }

 private:
  DelegateContext *dc_;
};

}

TfLiteDelegate *create_npu_delegate(DelegateContext *dc) {
  return tflite::TfLiteDelegateFactory::CreateSimpleDelegate(std::make_unique<NpuDelegate>(dc));
}

void delete_npu_delegate(TfLiteDelegate *d) { tflite::TfLiteDelegateFactory::DeleteSimpleDelegate(d); }

}
