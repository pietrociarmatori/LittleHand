from abc import ABC, abstractmethod


class LandmarkDetectorClientInterface(ABC):
    @abstractmethod
    def handle_landmark(self, normalized_hand_landmark: []):
        pass
