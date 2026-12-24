#include <torch/extension.h>
void exl3_moe_wide(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const std::vector<at::Tensor>&, const at::Tensor&, int, int, int64_t,
                   const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int, float, float);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("exl3_moe_wide", &exl3_moe_wide, py::call_guard<py::gil_scoped_release>()); }
