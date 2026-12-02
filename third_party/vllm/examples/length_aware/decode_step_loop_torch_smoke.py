# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the native EOS loop with a retained PyTorch CUDA graph."""

import argparse
import time
from pathlib import Path

import torch

from vllm.v1.worker.gpu.decode_step_loop import DeviceDecodeLoop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    cap = torch.full((1,), 8, dtype=torch.int32, device=device)
    steps = torch.zeros_like(cap)
    finished_index = torch.zeros_like(cap)
    sampled_ids = torch.zeros(2, dtype=torch.int64, device=device)
    eos_ids = torch.tensor([2, 3], dtype=torch.int64, device=device)
    token_limits = torch.full((2,), 9, dtype=torch.int32, device=device)
    fixture = torch.arange(20, 36, device=device, dtype=torch.int64).view(8, 2)
    output = torch.empty_like(fixture)

    def sample_next():
        sampled_ids.copy_(fixture.index_select(0, steps.long()).view(2))

    capture_stream = torch.cuda.Stream(device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(capture_stream):
        sample_next()
    torch.cuda.current_stream(device).wait_stream(capture_stream)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=capture_stream):
        sample_next()

    loop = DeviceDecodeLoop(
        args.library, graph, cap, sampled_ids, eos_ids, token_limits, output,
        steps, finished_index,
    )
    try:
        fixture[2, 1] = 3
        event = loop.launch()
        streamed = []
        while not event.query():
            streamed.extend(loop.read_steps(len(streamed)))
            time.sleep(0.00005)
        streamed.extend(loop.read_steps(len(streamed)))
        assert streamed == fixture[:3].tolist()
        assert steps.item() == 3
        assert finished_index.item() == 1
        torch.testing.assert_close(output[:3], fixture[:3])

        fixture[2, 1] = 25
        loop.launch().synchronize()
        assert steps.item() == 8
        assert finished_index.item() == -1
        torch.testing.assert_close(output, fixture)
    finally:
        loop.close()
    print("PASS: PyTorch grouped replay, host streaming, EOS, and full cap")


if __name__ == "__main__":
    main()
