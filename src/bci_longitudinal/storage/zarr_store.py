"""Zarr v3 signal store with sharding and Blosc2 compression for partial window reads."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from zarr.codecs import BloscCodec


class SignalZarrStore:
    """Manages a Zarr v3 hierarchy for immutable raw or derived electrophysiology arrays.

    Arrays are stored with shape ``(n_channels, n_samples)`` in ``float32``.
    Inner chunks span all channels for ``chunk_sec`` seconds so that temporal
    window slices require minimal chunk reads, while outer shards bundle
    multiple chunks into fewer physical objects for cloud/S3 efficiency.
    """

    def __init__(self, store_path: str | Path) -> None:
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        # Ensure root Zarr v3 group exists
        zarr.open_group(self.store_path, mode="a")

    def write_signal(
        self,
        zarr_path: str,
        data: np.ndarray,
        sampling_rate_hz: float,
        attrs: dict[str, Any] | None = None,
        chunk_sec: float = 4.0,
        chunks_per_shard: int = 16,
        overwrite: bool = False,
    ) -> str:
        """Write a 2D ``(n_channels, n_samples)`` array with Zarr v3 sharding + Blosc2."""
        arr_f32 = np.asarray(data, dtype=np.float32)
        if arr_f32.ndim != 2:
            raise ValueError(
                f"Expected 2D array (n_channels, n_samples), got shape {arr_f32.shape}"
            )

        n_channels, n_samples = arr_f32.shape
        if n_channels < 1 or n_samples < 1:
            raise ValueError(f"Signal array cannot be empty: shape={arr_f32.shape}")

        chunk_samples = max(1, min(n_samples, int(round(sampling_rate_hz * chunk_sec))))
        n_chunks_needed = math.ceil(n_samples / chunk_samples)
        shard_mult = max(1, min(chunks_per_shard, n_chunks_needed))
        shard_samples = chunk_samples * shard_mult

        root = zarr.open_group(self.store_path, mode="a")
        clean_path = zarr_path.strip("/")

        compressor = BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
        z_arr = root.create_array(
            name=clean_path,
            data=arr_f32,
            chunks=(n_channels, chunk_samples),
            shards=(n_channels, shard_samples),
            compressors=compressor,
            overwrite=overwrite,
        )

        if attrs:
            for key, value in attrs.items():
                z_arr.attrs[key] = value

        return clean_path

    def open_array(self, zarr_path: str) -> zarr.Array:
        """Open an existing Zarr v3 array in read-only mode."""
        root = zarr.open_group(self.store_path, mode="r")
        arr = root[zarr_path.strip("/")]
        if not isinstance(arr, zarr.Array):
            raise TypeError(f"Expected Zarr Array at '{zarr_path}', got {type(arr).__name__}")
        return arr

    def read_window(
        self,
        zarr_path: str,
        start_sample: int,
        end_sample: int,
        channel_indices: list[int] | None = None,
    ) -> np.ndarray:
        """Read a temporal window ``[start_sample, end_sample)`` via Zarr partial slicing."""
        if start_sample < 0 or end_sample <= start_sample:
            raise ValueError(f"Invalid sample window: [{start_sample}, {end_sample})")

        arr = self.open_array(zarr_path)
        n_samples = arr.shape[1]
        if end_sample > n_samples:
            raise ValueError(
                f"Window end {end_sample} exceeds stream length {n_samples} for '{zarr_path}'"
            )

        data = np.asarray(arr[:, start_sample:end_sample], dtype=np.float32)
        if channel_indices is not None:
            data = data[channel_indices, :]
        return data

    def read_full(self, zarr_path: str) -> np.ndarray:
        """Read the full 2D signal array into memory as float32."""
        arr = self.open_array(zarr_path)
        return np.asarray(arr[:], dtype=np.float32)

    def get_attrs(self, zarr_path: str) -> dict[str, Any]:
        """Return BIDS/NWB and stream attributes stored on the Zarr v3 array."""
        arr = self.open_array(zarr_path)
        return dict(arr.attrs)

    def exists(self, zarr_path: str) -> bool:
        """Return True if the array exists in this Zarr store."""
        root = zarr.open_group(self.store_path, mode="r")
        return zarr_path.strip("/") in root
