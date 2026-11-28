
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class Detection:
    label: str
    confidence: float
    box: list
    center: list
    source: str


@dataclass
class PerceptionResult:
    detections: list
    caption: Optional[str] = None
    query: Optional[str] = None
    timestamp: float = 0.0
    model: str = ""


class VisionModel(ABC):

    @abstractmethod
    def detect(self, image, query=None) -> PerceptionResult:
        pass

    @abstractmethod
    def describe(self, image) -> str:
        pass
