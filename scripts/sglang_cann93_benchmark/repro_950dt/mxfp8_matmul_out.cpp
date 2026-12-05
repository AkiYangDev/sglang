// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_quant_matmul_v5.h>
#include <memory>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {

std::shared_ptr<aclTensor> describe(const at::Tensor& tensor, aclDataType dtype) {
  auto* descriptor = aclCreateTensor(tensor.sizes().data(), tensor.dim(), dtype,
                                     tensor.strides().data(), 0, ACL_FORMAT_ND,
                                     tensor.sizes().data(), tensor.dim(), tensor.data_ptr());
  TORCH_CHECK(descriptor, "aclCreateTensor failed: ", aclGetRecentErrMsg());
  return {descriptor, [](aclTensor* value) { aclDestroyTensor(value); }};
}

void matmul_out(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& x_scale,
                const at::Tensor& weight_scale, const at::Tensor& workspace, const at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
              "MXFP8 matmul expects matrices");
  const auto rows = x.size(0);
  const auto width = weight.size(0);
  const auto inner = x.size(1);
  TORCH_CHECK(rows > 0 && width > 0 && inner > 0 && inner % 64 == 0 &&
                  weight.size(1) == inner && out.size(0) == rows && out.size(1) == width &&
                  x_scale.sizes() == at::IntArrayRef({rows, inner / 64, 2}) &&
                  weight_scale.sizes() == at::IntArrayRef({width, inner / 64, 2}),
              "Incompatible MXFP8 matrices, scales, or output");
  TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn && weight.scalar_type() == at::kFloat8_e4m3fn &&
                  x_scale.scalar_type() == at::kFloat8_e8m0fnu && weight_scale.scalar_type() == at::kFloat8_e8m0fnu &&
                  out.scalar_type() == at::kBFloat16 && workspace.scalar_type() == at::kByte && workspace.dim() == 1,
              "MXFP8 matmul expects FP8 matrices, E8M0 scales, BF16 output and a byte workspace");
  TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "MXFP8 matmul expects NPU tensors");
  for (const auto& tensor : {x, weight, x_scale, weight_scale, workspace, out}) {
    TORCH_CHECK(tensor.device() == x.device() && tensor.is_contiguous(),
                "MXFP8 matmul requires contiguous tensors on one device");
  }

  const auto xd = describe(x, ACL_FLOAT8_E4M3FN);
  const auto wd = describe(weight, ACL_FLOAT8_E4M3FN);
  const auto xs = describe(x_scale, ACL_FLOAT8_E8M0);
  const auto ws = describe(weight_scale, ACL_FLOAT8_E8M0);
  const auto yd = describe(out, ACL_BF16);
  constexpr int64_t group_size = (int64_t{1} << 32) | (int64_t{1} << 16) | 32;
  uint64_t bytes = 0;
  aclOpExecutor* executor = nullptr;
  const auto query = aclnnQuantMatmulV5GetWorkspaceSize(
      xd.get(), wd.get(), xs.get(), ws.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
      false, true, group_size, yd.get(), &bytes, &executor);
  TORCH_CHECK(query == ACL_SUCCESS, "MXFP8 matmul workspace query failed: ", aclGetRecentErrMsg());
  TORCH_CHECK(bytes <= static_cast<uint64_t>(workspace.numel()), "MXFP8 matmul workspace is too small");

  const auto stream = c10_npu::getCurrentNPUStream(x.device().index());
  for (const auto& tensor : {x, weight, x_scale, weight_scale, workspace, out}) {
    tensor.record_stream(stream);
  }
  const auto acl_stream = stream.stream(false);
  // Queued submission can outlive the caller. Keep descriptors and tensors
  // alive until submission, then rely on stream ordering for device execution.
  auto launch = [x, weight, x_scale, weight_scale, workspace, out, xd, wd, xs, ws, yd,
                 bytes, executor, acl_stream]() -> int {
    const auto status = aclnnQuantMatmulV5(bytes ? workspace.data_ptr() : nullptr,
                                         bytes, executor, acl_stream);
    TORCH_CHECK(status == ACL_SUCCESS, "MXFP8 matmul launch failed: ", aclGetRecentErrMsg());
    return status;
  };
  at_npu::native::OpCommand::RunOpApi("aclnnQuantMatmulV5", launch);
}

}  // namespace

TORCH_LIBRARY(sgl_ascend_mxfp8, m) {
  m.def("matmul_out(Tensor x, Tensor weight, Tensor x_scale, Tensor weight_scale, "
        "Tensor(a!) workspace, Tensor(b!) out) -> ()");
}

TORCH_LIBRARY_IMPL(sgl_ascend_mxfp8, PrivateUse1, m) {
  m.impl("matmul_out", matmul_out);
}
