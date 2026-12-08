# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-device decode graph for greedy, full-attention batches."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm.v1.worker.gpu.decode_step_loop import DeviceDecodeLoop


def _capture(function: Callable[[], None], device: torch.device):
    stream = torch.cuda.Stream(device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        function()
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        function()
    return graph


class GreedyDecodeGraph:
    """Derive next-step inputs and tokens inside the device-controlled loop."""

    @torch.inference_mode()
    def __init__(
        self,
        library: Path,
        forward: torch.cuda.CUDAGraph,
        compute_logits: Callable[[torch.Tensor], torch.Tensor],
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
        *,
        capacity: int,
        trace_tokens: torch.Tensor | None = None,
    ):
        self.input_ids = input_ids
        self.positions = positions
        self.seq_lens = seq_lens
        self.initial_ids = input_ids.clone()
        self.initial_positions = positions.clone()
        device = input_ids.device
        requests = input_ids.numel()
        self.cap = torch.zeros(1, device=device, dtype=torch.int32)
        self.steps = torch.zeros_like(self.cap)
        self.finished_index = torch.empty_like(self.cap)
        self.sampled = torch.zeros(requests, device=device, dtype=torch.int64)
        self.eos = torch.empty_like(self.sampled)
        self.limits = torch.empty(requests, device=device, dtype=torch.int32)
        self.tokens = torch.empty((capacity, requests), device=device, dtype=torch.int64)
        self.trace_rows = torch.zeros_like(self.sampled) if trace_tokens is not None else None
        self.trace_offsets = torch.zeros_like(self.sampled) if trace_tokens is not None else None

        def prepare():
            input_ids.copy_(torch.where(self.steps == 0, self.initial_ids, self.sampled))
            current_positions = self.initial_positions + self.steps
            positions.copy_(current_positions)
            seq_lens.copy_(current_positions + 1)
            block_indices = torch.div(current_positions, block_size, rounding_mode="floor")
            blocks = block_table.gather(1, block_indices.long().unsqueeze(1)).squeeze(1)
            slot_mapping.copy_(blocks * block_size + current_positions % block_size)

        def sample():
            logits = compute_logits(hidden_states)
            self.sampled.copy_(torch.argmax(logits, dim=-1))
            if trace_tokens is not None:
                self.sampled.copy_(
                    trace_tokens[self.trace_rows, self.trace_offsets + self.steps]
                )

        self.loop = DeviceDecodeLoop(
            library, forward, self.cap, self.sampled, self.eos, self.limits,
            self.tokens, self.steps, self.finished_index,
            prepare_graph=_capture(prepare, device),
            sample_graph=_capture(sample, device),
        )

    @torch.inference_mode()
    def launch(
        self, cap: int, eos_ids: list[int], remaining: list[int],
        *, trace_rows: torch.Tensor | None = None, trace_offsets: list[int] | None = None,
    ):
        if self.trace_rows is not None:
            assert trace_rows is not None and trace_offsets is not None
            self.trace_rows.copy_(trace_rows)
            self.trace_offsets.copy_(torch.tensor(trace_offsets, dtype=torch.long), non_blocking=True)
        self.initial_ids.copy_(self.input_ids)
        self.initial_positions.copy_(self.positions)
        self.cap.fill_(cap)
        self.eos.copy_(torch.tensor(eos_ids, dtype=torch.int64), non_blocking=True)
        self.limits.copy_(torch.tensor(remaining, dtype=torch.int32), non_blocking=True)
        return self.loop.launch()

    def read_steps(self, first: int = 0) -> list[list[int]]:
        return self.loop.read_steps(first)

    def close(self):
        self.loop.close()


@dataclass
class InFlightDecodeGroup:
    req_ids: list[str]
    graph: GreedyDecodeGraph
    finished: torch.cuda.Event
    commit: Callable[[int], None]
