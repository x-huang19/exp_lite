from dataclasses import dataclass

################################################################################
#

@dataclass
class WebDataSetShardConfig:
    samples_per_shard: int
    use_gzip_compression: bool
    shuffle_shards: bool
    queue_size: int


@dataclass
class SpeakerDataLoaderConfig:
    num_workers: int
    batch_size: int
    pin_memory: bool
    val_batch_size: int = 1
