# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wrap a retained CUDA decode graph in a device-controlled EOS loop."""

import ctypes
from pathlib import Path

import torch


class _DecodeStepBuffers(ctypes.Structure):
    _fields_ = [
        ("step_cap", ctypes.c_void_p),
        ("sampled_token_ids", ctypes.c_void_p),
        ("eos_token_ids", ctypes.c_void_p),
        ("remaining_token_limits", ctypes.c_void_p),
        ("output_token_ids", ctypes.c_void_p),
        ("completed_steps", ctypes.c_void_p),
        ("finished_request_index", ctypes.c_void_p),
        ("num_requests", ctypes.c_int32),
        ("capacity", ctypes.c_int32),
    ]


class DeviceDecodeLoop:
    """Replay an existing one-step graph without a CPU stop check per step."""

    def __init__(
        self,
        library_path: Path,
        step_graph: torch.cuda.CUDAGraph,
        step_cap: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        eos_token_ids: torch.Tensor,
        remaining_token_limits: torch.Tensor,
        output_token_ids: torch.Tensor,
        completed_steps: torch.Tensor,
        finished_request_index: torch.Tensor,
        *,
        prepare_graph: torch.cuda.CUDAGraph | None = None,
        sample_graph: torch.cuda.CUDAGraph | None = None,
    ):
        if output_token_ids.ndim != 2:
            raise ValueError("Output buffer must be shaped (steps, requests)")
        capacity, requests = output_token_ids.shape
        tensors = (
            (step_cap, torch.int32, (1,)),
            (sampled_token_ids, torch.int64, (requests,)),
            (eos_token_ids, torch.int64, (requests,)),
            (remaining_token_limits, torch.int32, (requests,)),
            (output_token_ids, torch.int64, (capacity, requests)),
            (completed_steps, torch.int32, (1,)),
            (finished_request_index, torch.int32, (1,)),
        )
        self.device = sampled_token_ids.device
        for tensor, dtype, shape in tensors:
            if (
                self.device.type != "cuda"
                or tensor.device != self.device
                or tensor.dtype != dtype
                or tensor.shape != shape
                or not tensor.is_contiguous()
            ):
                raise ValueError("Decode loop buffers must be contiguous and on one GPU")
        self.num_requests = requests
        self.buffers = tuple(tensor for tensor, _, _ in tensors)
        self.graphs = (prepare_graph, step_graph, sample_graph)
        self.library = ctypes.CDLL(str(library_path.resolve()))
        self.library.predbatch_create_decode_step_loop.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(_DecodeStepBuffers),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.library.predbatch_create_decode_step_loop.restype = ctypes.c_int
        self.library.predbatch_launch_decode_step_loop.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.library.predbatch_launch_decode_step_loop.restype = ctypes.c_int
        self.library.predbatch_read_decode_steps.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
        ]
        self.library.predbatch_read_decode_steps.restype = ctypes.c_int64
        self.library.predbatch_destroy_decode_step_loop.argtypes = [ctypes.c_void_p]
        self.library.predbatch_destroy_decode_step_loop.restype = None
        description = _DecodeStepBuffers(
            *(tensor.data_ptr() for tensor in self.buffers), requests, capacity
        )
        self.handle = ctypes.c_void_p()
        self.finished: torch.cuda.Event | None = None
        with torch.cuda.device(self.device):
            status = self.library.predbatch_create_decode_step_loop(
                *(graph.raw_cuda_graph() if graph is not None else None
                  for graph in self.graphs),
                ctypes.byref(description), ctypes.byref(self.handle),
            )
        if status:
            raise RuntimeError(f"Creating the CUDA decode loop failed with status {status}")

    def launch(self) -> torch.cuda.Event:
        if not self.handle:
            raise RuntimeError("The CUDA decode loop is closed")
        if self.finished is not None and not self.finished.query():
            raise RuntimeError("The CUDA decode loop already has an in-flight launch")
        stream = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device):
            status = self.library.predbatch_launch_decode_step_loop(
                self.handle, stream.cuda_stream
            )
        if status:
            raise RuntimeError(f"Launching the CUDA decode loop failed with status {status}")
        self.finished = torch.cuda.Event()
        self.finished.record(stream)
        return self.finished

    def read_steps(self, first: int = 0) -> list[list[int]]:
        """Read rows published so far, without synchronizing a CUDA stream."""
        if not self.handle:
            raise RuntimeError("The CUDA decode loop is closed")
        if first < 0:
            raise ValueError("First output step must be nonnegative")
        tokens = ctypes.POINTER(ctypes.c_int64)()
        completed = self.library.predbatch_read_decode_steps(
            self.handle, ctypes.byref(tokens)
        )
        return [
            tokens[step * self.num_requests:(step + 1) * self.num_requests]
            for step in range(first, completed)
        ]

    def close(self):
        if self.handle:
            if self.finished is not None:
                self.finished.synchronize()
            with torch.cuda.device(self.device):
                self.library.predbatch_destroy_decode_step_loop(self.handle)
            self.handle = ctypes.c_void_p()
