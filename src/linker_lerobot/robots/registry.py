"""Explicit backend registration without importing optional hardware libraries."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Generic, TypeVar

ConfigT = TypeVar("ConfigT")
BackendT = TypeVar("BackendT")


class BackendRegistry(Generic[ConfigT, BackendT]):
    """Resolve exact configuration classes; derived configs need their own registration."""

    def __init__(self, config_base: type[ConfigT], backend_base: type[BackendT]) -> None:
        self.config_base = config_base
        self.backend_base = backend_base
        self._factories: dict[type[ConfigT], Callable[[ConfigT, str], BackendT]] = {}

    def register(self, config_class: type[ConfigT], factory: Callable[[ConfigT, str], BackendT]) -> None:
        if not isinstance(config_class, type) or not issubclass(config_class, self.config_base):
            raise TypeError(f"config_class must inherit {self.config_base.__name__}")
        if not callable(factory):
            raise TypeError("backend factory must be callable")
        previous = self._factories.get(config_class)
        if previous is not None and previous is not factory:
            raise ValueError(f"Backend already registered for {config_class.__name__}")
        self._factories[config_class] = factory

    def register_lazy(self, config_class: type[ConfigT], module: str, name: str) -> None:
        def create(config: ConfigT, side: str) -> BackendT:
            return getattr(import_module(module), name)(config, side)

        self.register(config_class, create)

    def make(self, config: ConfigT, side: str) -> BackendT:
        factory = self._factories.get(type(config))
        if factory is None:
            raise ValueError(f"No backend registered for exact config type {type(config).__name__}")
        backend = factory(config, side)
        if not isinstance(backend, self.backend_base):
            raise TypeError(f"Backend factory must return {self.backend_base.__name__}")
        return backend
