// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

// Caller-owned device buffers. Keep them alive until all launches complete.
struct DecodeStepBuffers {
  const int32_t* step_cap;
  const int64_t* sampled_token_ids;
  const int64_t* eos_token_ids;
  const int32_t* remaining_token_limits;
  int64_t* output_token_ids;  // step-major, capacity * num_requests
  int32_t* completed_steps;
  int32_t* finished_request_index;  // first lane to finish, or -1
  int32_t num_requests;
  int32_t capacity;
};

struct DecodeStepLoop;

// Each execution of step_graph performs one step, writing sampled_token_ids.
// It can read completed_steps for its current zero-based step index.
extern "C" cudaError_t predbatch_create_decode_step_loop(
    cudaGraph_t prepare_graph, cudaGraph_t step_graph, cudaGraph_t sample_graph,
    const DecodeStepBuffers* buffers,
    DecodeStepLoop** result);
extern "C" cudaError_t predbatch_launch_decode_step_loop(DecodeStepLoop* loop,
                                                       cudaStream_t stream);
// Read-only host snapshot. Rows already published are valid until relaunch.
extern "C" int64_t predbatch_read_decode_steps(
    const DecodeStepLoop* loop, const int64_t** token_ids);
extern "C" void predbatch_destroy_decode_step_loop(DecodeStepLoop* loop);
