from abc import ABC, abstractmethod


class BaseProvider(ABC):
    @abstractmethod
    def fetch(self, *args, **kwargs):
        raise NotImplementedError