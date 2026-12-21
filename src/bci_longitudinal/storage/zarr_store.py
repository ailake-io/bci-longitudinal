"""Zarr v3 signal store supporting Local, Memory, and Cloud (S3/MinIO/GCS via fsspec)."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import zarr
from zarr.codecs import BloscCodec
from zarr.storage import FsspecStore, LocalStore, MemoryStore, StoreLike

StorageDType = Literal["float32", "int16"]


def _is_remote_uri(target: str | Path) -> bool:
    return isinstance(target, str) and "://" in target and not target.startswith("file://")


class SignalZarrStore:
    """Manages a Zarr v3 hierarchy for immutable raw or derived electrophysiology arrays.

    Supports local directories as well as remote object stores (``s3://``, ``gs://``,
    ``abfs://``, ``memory://``) via Zarr v3 ``FsspecStore`` / ``MemoryStore``.

    Arrays are stored with shape ``(n_channels, n_samples)`` in either ``float32`` or
    CF/NetCDF-style affine-quantized ``int16`` (with per-channel ``scale_factor`` and
    ``add_offset`` stored in Zarr attributes, transparently dequantized to ``float32`` on read).
    """

    def __init__(
        self,
        store_path: str | Path,
        handle_cache_size: int = 256,
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        self.storage_options = dict(storage_options or {})
        self._is_remote = _is_remote_uri(store_path)

        if self._is_remote:
            assert isinstance(store_path, str)
            self.store_uri = store_path.rstrip("/")
            self.store_path: Path | str = self.store_uri
            if self.store_uri.startswith("memory://"):
                self._zarr_store: StoreLike = MemoryStore()
            else:
                self._zarr_store = FsspecStore.from_url(
                    self.store_uri,
                    storage_options=self.storage_options or None,
                )
        else:
            raw_str = str(store_path)
            if raw_str.startswith("file://"):
                raw_str = raw_str[len("file://") :]
            local_path = Path(raw_str)
            local_path.mkdir(parents=True, exist_ok=True)
            self.store_path = local_path
            self.store_uri = str(local_path)
            self._zarr_store = LocalStore(local_path)

        self._handle_cache_size = max(1, handle_cache_size)
        self._lock = threading.RLock()
        self._root_ro: zarr.Group | None = None
        self._array_cache: OrderedDict[
            str, tuple[zarr.Array, np.ndarray | None, np.ndarray | None]
        ] = OrderedDict()
        # Ensure root Zarr v3 group exists
        zarr.open_group(self._zarr_store, mode="a")

    def clear_cache(self) -> None:
        """Clear cached read-only Zarr group and array handles."""
        with self._lock:
            self._array_cache.clear()
            self._root_ro = None

    def _get_ro_root(self) -> zarr.Group:
        if self._root_ro is None:
            self._root_ro = zarr.open_group(self._zarr_store, mode="r")
        return self._root_ro

    @staticmethod
    def _encode_int16(
        arr_f32: np.ndarray,
    ) -> tuple[np.ndarray, list[float], list[float]]:
        """Affine-quantize each channel to int16 [-32767, 32767] (CF/NetCDF convention)."""
        ch_min = np.nanmin(arr_f32, axis=1)
        ch_max = np.nanmax(arr_f32, axis=1)
        ch_min = np.where(np.isfinite(ch_min), ch_min, 0.0)
        ch_max = np.where(np.isfinite(ch_max), ch_max, 0.0)

        half_range = (ch_max - ch_min) / 2.0
        add_offset = (ch_max + ch_min) / 2.0
        scale_factor = np.where(half_range > 1e-12, half_range / 32767.0, 1.0)

        normalized = (arr_f32 - add_offset[:, np.newaxis]) / scale_factor[:, np.newaxis]
        quantized = np.clip(np.rint(normalized), -32767.0, 32767.0).astype(np.int16)
        return quantized, [float(s) for s in scale_factor], [float(o) for o in add_offset]

    def write_signal(
        self,
        zarr_path: str,
        data: np.ndarray,
        sampling_rate_hz: float,
        attrs: dict[str, Any] | None = None,
        chunk_sec: float = 4.0,
        chunks_per_shard: int = 16,
        overwrite: bool = False,
        storage_dtype: StorageDType = "float32",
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

        quant_meta: dict[str, Any] | None = None
        if storage_dtype == "int16":
            to_write, scales, offsets = self._encode_int16(arr_f32)
            quant_meta = {
                "dtype": "int16",
                "scale_factor": scales,
                "add_offset": offsets,
            }
        elif storage_dtype == "float32":
            to_write = arr_f32
        else:
            raise ValueError(f"Unsupported storage_dtype: '{storage_dtype}'")

        root = zarr.open_group(self._zarr_store, mode="a")
        clean_path = zarr_path.strip("/")

        compressor = BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
        z_arr = root.create_array(
            name=clean_path,
            data=to_write,
            chunks=(n_channels, chunk_samples),
            shards=(n_channels, shard_samples),
            compressors=compressor,
            overwrite=overwrite,
        )

        if attrs:
            for key, value in attrs.items():
                z_arr.attrs[key] = value
        if quant_meta is not None:
            z_arr.attrs["quantization"] = quant_meta

        with self._lock:
            self._array_cache.pop(clean_path, None)
            self._root_ro = None

        return clean_path

    def _get_cached_array(
        self,
        zarr_path: str,
    ) -> tuple[zarr.Array, np.ndarray | None, np.ndarray | None]:
        clean_path = zarr_path.strip("/")
        with self._lock:
            cached = self._array_cache.get(clean_path)
            if cached is not None:
                self._array_cache.move_to_end(clean_path)
                return cached

            root = self._get_ro_root()
            arr = root[clean_path]
            if not isinstance(arr, zarr.Array):
                raise TypeError(f"Expected Zarr Array at '{zarr_path}', got {type(arr).__name__}")

            scale_arr: np.ndarray | None = None
            offset_arr: np.ndarray | None = None
            quant = arr.attrs.get("quantization")
            if isinstance(quant, dict) and quant.get("dtype") == "int16":
                scale_arr = np.asarray(quant["scale_factor"], dtype=np.float32)[:, np.newaxis]
                offset_arr = np.asarray(quant["add_offset"], dtype=np.float32)[:, np.newaxis]

            entry = (arr, scale_arr, offset_arr)
            self._array_cache[clean_path] = entry
            if len(self._array_cache) > self._handle_cache_size:
                self._array_cache.popitem(last=False)
            return entry

    def open_array(self, zarr_path: str) -> zarr.Array:
        """Open (or return cached) an existing Zarr v3 array in read-only mode."""
        arr, _, _ = self._get_cached_array(zarr_path)
        return arr

    def update_attrs(self, zarr_path: str, updates: dict[str, Any]) -> None:
        """Update attributes on an existing Zarr v3 array and invalidate cached metadata."""
        clean_path = zarr_path.strip("/")
        root = zarr.open_group(self._zarr_store, mode="a")
        arr = root[clean_path]
        for k, v in updates.items():
            arr.attrs[k] = v
        with self._lock:
            self._array_cache.pop(clean_path, None)
            self._root_ro = None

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

        arr, scale_arr, offset_arr = self._get_cached_array(zarr_path)
        n_samples = arr.shape[1]
        if end_sample > n_samples:
            raise ValueError(
                f"Window end {end_sample} exceeds stream length {n_samples} for '{zarr_path}'"
            )

        raw = np.asarray(arr[:, start_sample:end_sample], dtype=np.float32)
        if scale_arr is not None and offset_arr is not None:
            raw = raw * scale_arr + offset_arr
        if channel_indices is not None:
            raw = raw[channel_indices, :]
        return raw

    def read_full(self, zarr_path: str) -> np.ndarray:
        """Read the full 2D signal array into memory as physical float32."""
        arr, scale_arr, offset_arr = self._get_cached_array(zarr_path)
        raw = np.asarray(arr[:], dtype=np.float32)
        if scale_arr is not None and offset_arr is not None:
            raw = raw * scale_arr + offset_arr
        return raw

    def get_attrs(self, zarr_path: str) -> dict[str, Any]:
        """Return BIDS/NWB and stream attributes stored on the Zarr v3 array."""
        arr = self.open_array(zarr_path)
        return dict(arr.attrs)

    def exists(self, zarr_path: str) -> bool:
        """Return True if the array exists in this Zarr store."""
        with self._lock:
            root = self._get_ro_root()
            return zarr_path.strip("/") in root
