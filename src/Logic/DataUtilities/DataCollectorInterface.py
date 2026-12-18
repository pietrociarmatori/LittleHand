from abc import ABC, abstractmethod


class DataCollectorInterface(ABC):
    @abstractmethod
    def collect_data(self):
        pass
