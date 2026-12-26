"""A live engine owns immutable adapter generations. Names are local to its service, never model aliases."""
from __future__ import annotations

import collections
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from serve.engine.errors import EngineDied, ModelBusy

REQUEST_KEY = object()  # a JSON client cannot send this key or choose a generation directly


def checked_name(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", value) or value.endswith("."):
        raise ValueError("LoRA name: 1 to 64 ASCII letters, digits, dots, underscores or dashes; "
                         "start with a letter or digit and do not end with a dot")
    return value


def check_directory(root: str, name: str) -> None:
    """Only direct children of the operator-owned root, never a URL, a link, or a request-supplied path."""
    try:
        if Path(root).is_absolute():
            directory = Path(root).resolve(strict=True) / name
            files = [directory / f for f in ("adapter_config.json", "adapter_model.safetensors")]
            if (directory.is_dir() and not directory.is_symlink() and directory.resolve(strict=True) == directory
                    and all(f.is_file() and not f.is_symlink() and f.resolve(strict=True) == f for f in files)):
                return
    except (OSError, RuntimeError):
        pass
    raise ValueError("LoRA: expected a local PEFT directory under --lora-root without links")


@dataclass(frozen=True)
class Binding:
    name: str
    generation: int
    epoch: int  # ProcessEngine.gen, changes on restart even when the object survives

    def row(self) -> dict:
        return {"lora_name": self.name, "generation": self.generation}


def _supported(engine) -> bool:
    # Phase 5 single-active-generation batch mode: the engine advertises lora=1 ALONGSIDE batch_slots=N;
    # batch requests no longer hold the service FIFO, so the engine's all-slots-drained check guards
    # generation switches (LORA commands refuse while any slot decodes) instead of the FIFO.
    return bool(getattr(engine, "lora_root", None) and getattr(engine, "info", {}).get("lora") == 1
                and hasattr(engine, "lora_command"))


def engine_key(engine, sampling) -> str:
    """Check the pin again after any restart, on every pass of this request (inside the service FIFO in solo
    mode; batch requests do not hold it - the engine's drained check guards the generation switches)."""
    binding = (sampling or {}).get(REQUEST_KEY)
    if binding is None:
        return ""
    if not _supported(engine) or engine.gen != binding.epoch:
        raise EngineDied("LoRA adapter lost on engine restart; load it again")
    return f" lora={binding.generation}"


def bound_generation(sampling) -> int:
    """The LoRA generation a request's binding pins; 0 when the request carries no adapter (the base). The batch
    slot matcher's wire carries it (PMATCH <handle> <gen>) so the engine skips slots tagged for another generation."""
    b = (sampling or {}).get(REQUEST_KEY)
    return b.generation if b is not None else 0


class Registry:
    """One registry per service. The lock protects name changes and pins; only changes acquire the FIFO,
    always before this lock. The engine executes the change or refuses it before the directory is updated."""

    def __init__(self):
        self.lock = threading.Lock()
        self.entries: dict[str, Binding] = {}
        self.users = collections.Counter()
        self.serial = 0

    def _expire(self, engine) -> None:
        # Never silently reload a name from potentially changed files after a process restart or unload.
        if self.entries and (not engine.alive() or next(iter(self.entries.values())).epoch != engine.gen):
            self.entries.clear()

    def rows(self, engine) -> list:
        with self.lock:
            self._expire(engine)
            return [binding.row() for binding in self.entries.values()]

    @contextmanager
    def pin(self, engine, name):
        """Pin before queueing. Even a client disconnect or a prompt validation error releases the pin."""
        name = checked_name(name)
        with self.lock:
            self._expire(engine)
            binding = self.entries.get(name)
            if binding is None or not _supported(engine):
                raise ValueError("LoRA adapter not loaded; register it with /v1/load_lora_adapter")
            self.users[binding] += 1
        try:
            yield binding
        finally:
            with self.lock:
                self.users[binding] -= 1
                if not self.users[binding]:
                    del self.users[binding]

    def change(self, svc, req: dict, load: bool) -> dict:
        if set(req) != {"lora_name"}:
            raise ValueError('send only {"lora_name":"NAME"}; paths are not accepted')
        name = checked_name(req["lora_name"])
        engine = svc.engine
        root = getattr(engine, "lora_root", None)
        if not root:
            raise ValueError("runtime LoRA is disabled; start with --lora-root DIR")
        if load:
            check_directory(root, name)
        if not svc.fifo.acquire(blocking=False):
            raise ModelBusy("an engine request is in flight")
        try:
            svc.ensure_loaded()
            with self.lock:
                self._expire(engine)
                if not _supported(engine):
                    raise ValueError("this engine does not support runtime LoRA")
                binding = self.entries.get(name)
                if load:
                    if binding is not None:
                        raise ValueError("LoRA adapter already loaded; unload it before replacing it")
                    self.serial += 1
                    binding = Binding(name, self.serial, engine.gen)
                    engine.lora_command(binding.generation, name)
                    self.entries[name] = binding
                else:
                    if binding is None:
                        raise ValueError("LoRA adapter not loaded")
                    if self.users[binding]:
                        raise ModelBusy("a queued or running request holds this LoRA adapter")
                    engine.lora_command(binding.generation)
                    del self.entries[name]
                svc.last_request_at = time.time()
                return binding.row()
        finally:
            svc.fifo.release()
