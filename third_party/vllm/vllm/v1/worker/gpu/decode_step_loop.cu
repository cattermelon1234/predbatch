// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "decode_step_loop.h"

#include <initializer_list>
#include <new>

struct DecodeStepLoop {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  int64_t* host_progress = nullptr;
};

namespace {

__global__ void begin_group(DecodeStepBuffers buffers,
                            cudaGraphConditionalHandle running) {
  *buffers.completed_steps = 0;
  *buffers.finished_request_index = -1;
  cudaGraphSetConditional(running, *buffers.step_cap > 0);
}

__global__ void finish_step(DecodeStepBuffers buffers,
                            cudaGraphConditionalHandle running,
                            int64_t* progress) {
  const int lane = threadIdx.x;
  const int step = *buffers.completed_steps;
  bool finished = false;
  if (lane < buffers.num_requests) {
    const int64_t token = buffers.sampled_token_ids[lane];
    buffers.output_token_ids[step * buffers.num_requests + lane] = token;
    const int64_t eos = buffers.eos_token_ids[lane];
    finished = (eos >= 0 && token == eos) ||
               step + 1 >= buffers.remaining_token_limits[lane];
  }
  const unsigned finished_lanes = __ballot_sync(0xffffffffu, finished);
  if (lane == 0) {
    *buffers.completed_steps = step + 1;
    *buffers.finished_request_index = __ffs(finished_lanes) - 1;
    const int cap = min(*buffers.step_cap, buffers.capacity);
    cudaGraphSetConditional(running, finished_lanes == 0 && step + 1 < cap);
    // Publish immutable rows to the host in step order.
    for (int request = 0; request < buffers.num_requests; ++request) {
      progress[1 + step * buffers.num_requests + request] =
          buffers.sampled_token_ids[request];
    }
    __threadfence_system();
    *reinterpret_cast<volatile int64_t*>(progress) = step + 1;
  }
}

cudaError_t build_graph(DecodeStepLoop& loop, cudaGraph_t prepare_graph,
                        cudaGraph_t step_graph, cudaGraph_t sample_graph,
                        DecodeStepBuffers buffers) {
  const size_t bytes = (1 + static_cast<size_t>(buffers.capacity) *
                             buffers.num_requests) * sizeof(int64_t);
  cudaError_t status = cudaHostAlloc(&loop.host_progress, bytes, cudaHostAllocMapped);
  if (status != cudaSuccess) {
    return status;
  }
  *loop.host_progress = 0;
  int64_t* device_progress = nullptr;
  status = cudaHostGetDevicePointer(&device_progress, loop.host_progress, 0);
  if (status != cudaSuccess) {
    return status;
  }

  status = cudaGraphCreate(&loop.graph, 0);
  if (status != cudaSuccess) {
    return status;
  }

  cudaGraphConditionalHandle running;
  status = cudaGraphConditionalHandleCreate(&running, loop.graph, 0, 0);
  if (status != cudaSuccess) {
    return status;
  }

  void* arguments[] = {&buffers, &running};
  cudaKernelNodeParams init{};
  init.func = reinterpret_cast<void*>(begin_group);
  init.gridDim = dim3(1);
  init.blockDim = dim3(1);
  init.kernelParams = arguments;
  cudaGraphNode_t begin;
  status = cudaGraphAddKernelNode(&begin, loop.graph, nullptr, 0, &init);
  if (status != cudaSuccess) {
    return status;
  }

  cudaGraphNodeParams conditional{};
  conditional.type = cudaGraphNodeTypeConditional;
  conditional.conditional.handle = running;
  conditional.conditional.type = cudaGraphCondTypeWhile;
  conditional.conditional.size = 1;
  cudaGraphNode_t repeat;
  status = cudaGraphAddNode(&repeat, loop.graph, &begin, 1, &conditional);
  if (status != cudaSuccess) {
    return status;
  }

  cudaGraph_t body = conditional.conditional.phGraph_out[0];
  cudaGraphNode_t previous = nullptr;
  for (cudaGraph_t graph : {prepare_graph, step_graph, sample_graph}) {
    if (graph == nullptr) {
      continue;
    }
    cudaGraphNode_t step;
    status = cudaGraphAddChildGraphNode(
        &step, body, previous == nullptr ? nullptr : &previous,
        previous == nullptr ? 0 : 1, graph);
    if (status != cudaSuccess) {
      return status;
    }
    previous = step;
  }

  cudaKernelNodeParams finish{};
  finish.func = reinterpret_cast<void*>(finish_step);
  finish.gridDim = dim3(1);
  finish.blockDim = dim3(32);
  void* finish_arguments[] = {&buffers, &running, &device_progress};
  finish.kernelParams = finish_arguments;
  cudaGraphNode_t end;
  status = cudaGraphAddKernelNode(&end, body, &previous, 1, &finish);
  if (status != cudaSuccess) {
    return status;
  }
  return cudaGraphInstantiate(&loop.executable, loop.graph, 0);
}

}  // namespace

extern "C" cudaError_t predbatch_create_decode_step_loop(
    cudaGraph_t prepare_graph, cudaGraph_t step_graph, cudaGraph_t sample_graph,
    const DecodeStepBuffers* buffers,
    DecodeStepLoop** result) {
  if (result == nullptr) {
    return cudaErrorInvalidValue;
  }
  *result = nullptr;
  if (step_graph == nullptr || buffers == nullptr || buffers->num_requests < 1 ||
      buffers->num_requests > 32 || buffers->capacity < 1 ||
      buffers->step_cap == nullptr || buffers->sampled_token_ids == nullptr ||
      buffers->eos_token_ids == nullptr ||
      buffers->remaining_token_limits == nullptr ||
      buffers->output_token_ids == nullptr ||
      buffers->completed_steps == nullptr ||
      buffers->finished_request_index == nullptr) {
    return cudaErrorInvalidValue;
  }
  auto* loop = new (std::nothrow) DecodeStepLoop;
  if (loop == nullptr) {
    return cudaErrorMemoryAllocation;
  }
  const cudaError_t status = build_graph(*loop, prepare_graph, step_graph, sample_graph, *buffers);
  if (status != cudaSuccess) {
    predbatch_destroy_decode_step_loop(loop);
    return status;
  }
  *result = loop;
  return cudaSuccess;
}

extern "C" cudaError_t predbatch_launch_decode_step_loop(DecodeStepLoop* loop,
                                                       cudaStream_t stream) {
  if (loop == nullptr) {
    return cudaErrorInvalidValue;
  }
  __atomic_store_n(loop->host_progress, int64_t{0}, __ATOMIC_RELEASE);
  return cudaGraphLaunch(loop->executable, stream);
}

extern "C" int64_t predbatch_read_decode_steps(
    const DecodeStepLoop* loop, const int64_t** token_ids) {
  *token_ids = loop->host_progress + 1;
  return __atomic_load_n(loop->host_progress, __ATOMIC_ACQUIRE);
}

extern "C" void predbatch_destroy_decode_step_loop(DecodeStepLoop* loop) {
  if (loop == nullptr) {
    return;
  }
  if (loop->executable != nullptr) {
    cudaGraphExecDestroy(loop->executable);
  }
  if (loop->graph != nullptr) {
    cudaGraphDestroy(loop->graph);
  }
  if (loop->host_progress != nullptr) {
    cudaFreeHost(loop->host_progress);
  }
  delete loop;
}
