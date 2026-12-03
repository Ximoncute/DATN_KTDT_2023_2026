#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace npu {

enum class OpKind {
  Conv2D,
  DepthwiseConv2D,
  FullyConnected,
  MaxPool2D,
  AveragePool2D,
  Add,
  LeakyRelu,
  Concatenation,
  ResizeNearest,
  Reshape,
  Softmax,
  Unknown
};

enum class Padding { Same, Valid };
enum class Activation { None, Relu, Relu6, ReluN1To1, Other };

struct QuantParams {
  std::vector<float> scale;
  std::vector<int64_t> zero_point;
  int dim = 0;
};

struct TensorInfo {
  std::string name;
  int type = 0;
  bool is_int8 = false;
  bool is_int32 = false;
  std::vector<int> shape;
  QuantParams q;
  const uint8_t *data = nullptr;
  size_t bytes = 0;
  size_t elements() const;
  float scale() const { return q.scale.empty() ? 0.0f : q.scale[0]; }
  int32_t zero_point() const { return q.zero_point.empty() ? 0 : (int32_t)q.zero_point[0]; }
};

struct OpInfo {
  OpKind kind = OpKind::Unknown;
  std::string kind_name;
  std::vector<int> inputs;
  std::vector<int> outputs;
  Padding padding = Padding::Valid;
  Activation activation = Activation::None;
  int stride_h = 1, stride_w = 1;
  int dilation_h = 1, dilation_w = 1;
  int filter_h = 1, filter_w = 1;
  int depth_multiplier = 1;
  int axis = 0;
  float alpha = 0.0f;
  float beta = 1.0f;
  bool align_corners = false;
  bool half_pixel_centers = false;
  bool keep_num_dims = false;
};

struct Model {
  std::string path;
  std::string name;
  std::vector<uint8_t> buffer;
  std::vector<TensorInfo> tensors;
  std::vector<OpInfo> ops;
  std::vector<int> inputs;
  std::vector<int> outputs;
};

Model load_model(const std::string &path);
const char *op_kind_name(OpKind kind);

}
