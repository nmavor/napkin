// Standalone Linux XDNA 2 test of the Qwen4 E3 dense prefill program.
// No model, HIP runtime, power setting or inference server required.
#include "../kernels/native/gfx1151/npu_e3/xrt_linux.h"
#include <filesystem>
#include <fstream>
#include <iostream>

static std::string read_file(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Cannot read " + path.string());
  return {std::istreambuf_iterator<char>(in), {}};
}

// bfp16ebs8: 8 signed mantissas per shared exponent. Encode +1 or -1.
static void fill(xrt::bo &bo, int sign) {
  auto p = bo.map<uint8_t *>();
  for (size_t i = 0; i < bo.size(); i += 9) {
    p[i] = 127;
    std::memset(p + i + 1, sign * 64, 8);
  }
  bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, bo.size(), 0);
}

int main() try {
  constexpr size_t M = 256, K = 2048, N = 4096;
  const std::string prefix = "kernels/qwen4-35b-a3b/npu/densa_M256_K2048_N4096/"
                             "e3_x1bf16_M256_K2048_N4096_c64a16k128n128_lr";
  const auto instructions = read_file(prefix + ".bin");
  const auto data = read_file(prefix + ".xclbin");
  if (instructions.size() != 11024 || data.size() != 138222)
    throw std::runtime_error("Unexpected Qwen4 E3 program size");
  xrt::xclbin file(data);
  const auto kernels = file.get_kernels();
  if (kernels.size() != 1) throw std::runtime_error("Expected one kernel");
  const auto argc = kernels.front().get_num_args();
  if (argc != 6 && argc != 8) throw std::runtime_error("Unexpected E3 ABI");
  xrt::device dev(0);
  xrt::hw_context context(dev, dev.register_xclbin(file));
  xrt::kernel kernel(context, kernels.front().get_name());
  xrt::bo code(dev, instructions.size(), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  std::memcpy(code.map<void *>(), instructions.data(), code.size());
  code.sync(XCL_BO_SYNC_BO_TO_DEVICE, code.size(), 0);
  xrt::bo a(dev, M*K/8*9, xrt::bo::flags::host_only, kernel.group_id(3));
  xrt::bo b(dev, K*N/8*9, xrt::bo::flags::host_only, kernel.group_id(4));
  xrt::bo c(dev, M*N*2, xrt::bo::flags::host_only, kernel.group_id(5));
  xrt::run run(kernel);
  run.set_arg(0, uint64_t{3});
  run.set_arg(1, code);
  run.set_arg(2, static_cast<uint32_t>(code.size() / 4));
  run.set_arg(3, a);
  run.set_arg(4, b);
  run.set_arg(5, c);
  if (argc == 8) {
    run.set_arg(6, a);
    run.set_arg(7, a);
  }
  fill(b, 1);
  for (int sign : {1, -1}) {
    fill(a, sign);
    auto out = c.map<uint16_t *>();
    std::fill_n(out, M*N, 0x7fc0);
    c.sync(XCL_BO_SYNC_BO_TO_DEVICE, c.size(), 0);
    run.start();
    if (run.wait2(std::chrono::seconds(5)) == std::cv_status::timeout)
      throw std::runtime_error("XDNA 2 command timed out");
    c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, c.size(), 0);
    const uint16_t expected = sign > 0 ? 0x4500 : 0xc500; // +/-2048 BF16
    const auto matches = std::count(out, out + M*N, expected);
    std::cout << "Qwen4 E3 M256 K2048 N4096, expected " << sign*int(K)
              << ": " << matches << "/" << M*N << " correct, first BF16 0x"
              << std::hex << out[0] << std::dec << std::endl;
    if (matches != M*N) return 1;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
