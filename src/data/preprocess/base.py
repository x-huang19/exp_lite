from abc import abstractmethod

from src.data.training_batch import SpecLineDataSample

################################################################################
# base preprocessor

class Preprocessor:
    @abstractmethod
    def process(
        self, sample: SpecLineDataSample
    ) -> SpecLineDataSample:
        # process a sample in a particular way and generate one or more
        # new samples
        pass
