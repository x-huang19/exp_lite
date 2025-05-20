from abc import abstractmethod

from src.data.training_batch import SpeakerClassificationDataSample

################################################################################
# base preprocessor

class Preprocessor:
    @abstractmethod
    def process(
        self, sample: SpeakerClassificationDataSample
    ) -> SpeakerClassificationDataSample:
        # process a sample in a particular way and generate one or more
        # new samples
        pass
