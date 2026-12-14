"""Immutable camera payloads that can be archived without another image encode."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EncodedImage:
    data: bytes
    encoding: str  # png or jpeg
