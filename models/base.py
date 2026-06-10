from abc import ABC, abstractmethod


class BaseModel(ABC):
    @abstractmethod
    def score(self, title: str) -> dict[str, float]: ...
