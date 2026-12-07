// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "decode_step_loop.h"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kRequests = 2;
constexpr int kCapacity = 8;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

void expect(bool condition, const char* description) {
  if (!condition) {
    std::fprintf(stderr, "%s\n", description);
    std::exit(1);
  }
}

template <typename T>
T* device_buffer(size_t items) {
  T* pointer;
  require(cudaMalloc(&pointer, items * sizeof(T)), "cudaMalloc");
  return pointer;
}

template <typename T>
void upload(T* device, const T* host, size_t items) {
  require(cudaMemcpy(device, host, items * sizeof(T), cudaMemcpyHostToDevice),
          "host-to-device copy");
}

__global__ void sample_fixture(const int64_t* tokens, const int32_t* steps,
                               int64_t* sampled) {
  const int lane = threadIdx.x;
  if (lane < kRequests) {
    sampled[lane] = tokens[*steps * kRequests + lane];
  }
}

}  // namespace

int main() {
  auto* cap = device_buffer<int32_t>(1);
  auto* tokens = device_buffer<int64_t>(kRequests * kCapacity);
  auto* sampled = device_buffer<int64_t>(kRequests);
  auto* eos = device_buffer<int64_t>(kRequests);
  auto* limits = device_buffer<int32_t>(kRequests);
  auto* output = device_buffer<int64_t>(kRequests * kCapacity);
  auto* steps = device_buffer<int32_t>(1);
  auto* finish = device_buffer<int32_t>(1);

  cudaGraph_t one_step;
  require(cudaGraphCreate(&one_step, 0), "create one-step graph");
  void* arguments[] = {&tokens, &steps, &sampled};
  cudaKernelNodeParams sample{};
  sample.func = reinterpret_cast<void*>(sample_fixture);
  sample.gridDim = dim3(1);
  sample.blockDim = dim3(kRequests);
  sample.kernelParams = arguments;
  cudaGraphNode_t sample_node;
  require(cudaGraphAddKernelNode(&sample_node, one_step, nullptr, 0, &sample),
          "add fixture sampling node");

  const DecodeStepBuffers buffers{cap, sampled, eos, limits, output,
                                  steps, finish, kRequests, kCapacity};
  DecodeStepLoop* loop = nullptr;
  require(predbatch_create_decode_step_loop(nullptr, one_step, nullptr, &buffers, &loop),
          "create conditional decode step loop");
  const std::array<int64_t, kRequests> eos_tokens{2, 3};
  upload(eos, eos_tokens.data(), eos_tokens.size());

  std::array<int64_t, kRequests * kCapacity> stream{};
  auto run = [&](int32_t step_cap, int32_t second_limit, int eos_step,
                 int expected_steps, int expected_lane) {
    for (int i = 0; i < static_cast<int>(stream.size()); ++i) {
      stream[i] = 20 + i;
    }
    if (eos_step > 0) {
      stream[(eos_step - 1) * kRequests + 1] = eos_tokens[1];
    }
    const std::array<int32_t, kRequests> request_limits{kCapacity + 1,
                                                        second_limit};
    upload(cap, &step_cap, 1);
    upload(limits, request_limits.data(), request_limits.size());
    upload(tokens, stream.data(), stream.size());

    require(predbatch_launch_decode_step_loop(loop, nullptr), "launch group");
    int32_t actual_steps;
    int32_t actual_lane;
    require(cudaMemcpy(&actual_steps, steps, sizeof(actual_steps),
                       cudaMemcpyDeviceToHost),
            "read completed group length");
    require(cudaMemcpy(&actual_lane, finish, sizeof(actual_lane),
                       cudaMemcpyDeviceToHost),
            "read finished request");
    expect(actual_steps == expected_steps, "unexpected group length");
    expect(actual_lane == expected_lane, "unexpected finished request");
    std::array<int64_t, kRequests * kCapacity> observed{};
    if (actual_steps > 0) {
      require(cudaMemcpy(observed.data(), output,
                         actual_steps * kRequests * sizeof(int64_t),
                         cudaMemcpyDeviceToHost),
              "read buffered output");
      for (int i = 0; i < actual_steps * kRequests; ++i) {
        expect(observed[i] == stream[i], "unexpected output token");
      }
    }
  };

  run(8, 9, 3, 3, 1);   // EOS ends the group.
  run(8, 9, -1, 8, -1); // Replay resets the prior EOS.
  run(8, 2, -1, 2, 1);  // The length limit ends the group.
  run(1, 9, -1, 1, -1); // Single-step control.
  run(0, 9, -1, 0, -1); // Zero scheduled steps.
  run(99, 9, -1, 8, -1);  // Fixed output capacity is respected.

  predbatch_destroy_decode_step_loop(loop);
  require(cudaGraphDestroy(one_step), "destroy fixture graph");
  for (void* ptr : {static_cast<void*>(cap), static_cast<void*>(tokens),
                    static_cast<void*>(sampled), static_cast<void*>(eos),
                    static_cast<void*>(limits), static_cast<void*>(output),
                    static_cast<void*>(steps), static_cast<void*>(finish)}) {
    require(cudaFree(ptr), "cudaFree");
  }
  std::puts("PASS: GPU early exit, cap, length limit, and repeated launch");
}
