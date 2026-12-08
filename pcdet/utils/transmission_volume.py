"""File-volume measurements from the tensors and bitstreams used in evaluation."""
import json
from pathlib import Path

import numpy as np
import torch


class TransmissionWriter:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.frames = []

    def write(self, frame, f3, f4, symbols, geometry_channel):
        if not frame or Path(frame).name != frame:
            raise ValueError("Frame ID must be a single path component")
        if symbols is None or symbols.dtype != torch.int8 or symbols.ndim != 2:
            raise ValueError("Evaluation must provide the transmitted int8 components")
        path = self.root / frame
        path.mkdir(parents=True, exist_ok=True)
        source_files = []
        for name, tensor in (("F3", f3), ("F4", f4)):
            for suffix, values, dtype in (
                ("indices", tensor.indices, np.int32),
                ("attributes", tensor.features, np.float32),
            ):
                file = path / f"{name}_{suffix}.npy"
                np.save(file, values.detach().cpu().numpy().astype(dtype, copy=False))
                source_files.append(file)
        attribute_file = path / "attributes_int8.npy"
        np.save(attribute_file, symbols.detach().cpu().numpy(), allow_pickle=False)
        payload = None if geometry_channel is None else geometry_channel.last_payload
        stats = {} if geometry_channel is None else dict(geometry_channel.last_stats)
        if payload is not None:
            for name, values in payload.items():
                (path / name).write_bytes(values)
        geometry_bytes = (
            None if payload is None else (path / "geometry_ldpc.bin").stat().st_size
        )
        source_bytes = sum(file.stat().st_size for file in source_files)
        attribute_bytes = attribute_file.stat().st_size
        coded_bytes = (
            None if geometry_bytes is None else geometry_bytes + attribute_bytes
        )
        rows, channels = symbols.shape
        record = dict(
            frame=frame,
            uncompressed_bytes=source_bytes,
            attribute_file_bytes=attribute_bytes,
            geometry_file_bytes=geometry_bytes,
            coded_bytes=coded_bytes,
            compression_ratio=None
            if coded_bytes is None
            else source_bytes / coded_bytes,
            attribute_real_components=symbols.numel(),
            attribute_complex_channel_uses=((rows + 1) // 2) * channels,
            attribute_quantization_step=0.1,
            **stats,
        )
        (path / "volume.json").write_text(json.dumps(record, indent=2) + "\n")
        self.frames.append(record)

    def summarize(self):
        source = sum(frame["uncompressed_bytes"] for frame in self.frames)
        coded = (
            sum(frame["coded_bytes"] for frame in self.frames)
            if self.frames
            and all(frame["coded_bytes"] is not None for frame in self.frames)
            else None
        )
        result = dict(
            frames=len(self.frames),
            uncompressed_bytes=source,
            coded_bytes=coded,
            compression_ratio=source / coded if coded else None,
            measurement="F3/F4 .npy files divided by packed LDPC and int8 .npy files",
            normalization_factor_overhead_included=False,
        )
        (self.root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
