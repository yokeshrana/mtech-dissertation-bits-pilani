"""Saving/loading router predictions so analysis never needs the models."""
from __future__ import annotations

import fcntl
import json
import os
import resource
import sys
from pathlib import Path

import numpy as np

from .routers import RouterOutput
from .schema import K


class PredictionCheckpoint:
    """Durably append one routed example at a time and restore completed outputs."""

    _FORMAT_VERSION = 1

    def __init__(self, path: Path, signature: str, ids: list[str], labels: np.ndarray):
        self.path = Path(path)
        self.ids = ids
        self.labels = np.asarray(labels, dtype=int).tolist()
        self.records: list[dict] = []
        if len(self.ids) != len(self.labels):
            raise ValueError("checkpoint IDs and labels must have the same length")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a+b")
        ready = False
        try:
            try:
                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"checkpoint is already in use: {self.path}") from exc
            self._load_or_initialize(signature)
            ready = True
        finally:
            if not ready:
                self._file.close()

    def _write_line(self, record: dict) -> None:
        line = (json.dumps(record, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()
        self._file.seek(0, os.SEEK_END)
        self._file.write(line)
        self._file.flush()
        os.fsync(self._file.fileno())

    def _load_or_initialize(self, signature: str) -> None:
        self._file.seek(0)
        content = self._file.read()
        if not content:
            self._write_header(signature)
            return

        if not content.endswith(b"\n"):
            last_newline = content.rfind(b"\n")
            content = content[:last_newline + 1] if last_newline >= 0 else b""
            self._file.seek(len(content))
            self._file.truncate()
            self._file.flush()
            os.fsync(self._file.fileno())
        if not content:
            self._write_header(signature)
            return

        lines = content.splitlines()
        try:
            header = json.loads(lines[0])
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"invalid checkpoint header in {self.path}") from exc
        expected = {
            "kind": "header",
            "format_version": self._FORMAT_VERSION,
            "signature": signature,
            "n": len(self.ids),
            "ids": self.ids,
            "labels": self.labels,
        }
        if not isinstance(header, dict) or any(header.get(key) != value for key, value in expected.items()):
            raise ValueError(
                f"checkpoint does not match this run: {self.path}; remove it to start a fresh run"
            )
        if len(lines) - 1 > len(self.ids):
            raise ValueError(f"checkpoint contains too many results: {self.path}")

        for index, line in enumerate(lines[1:]):
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"invalid checkpoint record {index + 1} in {self.path}") from exc
            if (
                not isinstance(record, dict)
                or record.get("kind") != "result"
                or record.get("index") != index
                or record.get("id") != self.ids[index]
                or record.get("label") != self.labels[index]
            ):
                raise ValueError(f"invalid checkpoint sequence at record {index + 1} in {self.path}")
            try:
                probs = np.asarray(record["probs"], dtype=float)
                latency = float(record["latency_s"])
                elapsed = float(record["elapsed_s"])
                int(record["input_tokens"])
                int(record["output_tokens"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid checkpoint values at record {index + 1} in {self.path}") from exc
            if (
                probs.shape != (K,)
                or not np.isfinite(probs).all()
                or not np.isfinite([latency, elapsed]).all()
                or latency < 0
                or elapsed < 0
            ):
                raise ValueError(f"invalid checkpoint values at record {index + 1} in {self.path}")
            self.records.append(record)

    def _write_header(self, signature: str) -> None:
        self._write_line({
            "kind": "header",
            "format_version": self._FORMAT_VERSION,
            "signature": signature,
            "n": len(self.ids),
            "ids": self.ids,
            "labels": self.labels,
        })

    @property
    def completed(self) -> int:
        return len(self.records)

    @property
    def elapsed_s(self) -> float:
        return float(self.records[-1]["elapsed_s"]) if self.records else 0.0

    def append(
        self,
        index: int,
        probs: np.ndarray,
        latency_s: float,
        input_tokens: int,
        output_tokens: int,
        elapsed_s: float,
    ) -> None:
        if index != self.completed or index >= len(self.ids):
            raise ValueError(f"checkpoint result index {index} is out of sequence")
        probabilities = np.asarray(probs, dtype=float)
        if (
            probabilities.shape != (K,)
            or not np.isfinite(probabilities).all()
            or not np.isfinite([latency_s, elapsed_s]).all()
            or latency_s < 0
            or elapsed_s < 0
        ):
            raise ValueError(f"invalid values for checkpoint result {index}")
        record = {
            "kind": "result",
            "index": index,
            "id": self.ids[index],
            "label": self.labels[index],
            "probs": probabilities.tolist(),
            "latency_s": float(latency_s),
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "elapsed_s": float(elapsed_s),
        }
        self._write_line(record)
        self.records.append(record)

    def to_output(self) -> RouterOutput:
        if not self.records:
            raise ValueError("cannot build predictions from an empty checkpoint")
        return RouterOutput(
            probs=np.asarray([record["probs"] for record in self.records], dtype=float),
            latency_s=np.asarray([record["latency_s"] for record in self.records], dtype=float),
            input_tokens=np.asarray([record["input_tokens"] for record in self.records], dtype=int),
            output_tokens=np.asarray([record["output_tokens"] for record in self.records], dtype=int),
        )

    def complete(self) -> None:
        if self.completed != len(self.ids):
            raise RuntimeError(f"cannot complete an unfinished checkpoint: {self.path}")
        self._file.flush()
        os.fsync(self._file.fileno())

    def close(self) -> None:
        if not self._file.closed:
            fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
            self._file.close()

    def __enter__(self) -> "PredictionCheckpoint":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def peak_rss_mb() -> float:
    """Peak resident memory of this process (macOS reports bytes, Linux kilobytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def pred_path(out_dir: str | Path, dataset: str, router: str, split: str, mode: str, tag: str = "") -> Path:
    suffix = f"__{tag}" if tag else ""
    return Path(out_dir) / f"{dataset}__{router}__{split}__{mode}{suffix}"


def save_predictions(path: Path, out: RouterOutput, y: np.ndarray, ids: list[str], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        Path(f"{path}.npz"), probs=out.probs, latency=out.latency_s, in_tok=out.input_tokens,
        out_tok=out.output_tokens, y=y, ids=np.array(ids),
    )
    Path(f"{path}.json").write_text(json.dumps(meta, indent=2))


def load_predictions(path: Path) -> dict:
    z = np.load(Path(f"{path}.npz"), allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(Path(f"{path}.json").read_text())
    return d
