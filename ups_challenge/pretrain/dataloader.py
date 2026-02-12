import random
from functools import partial

import numpy as np
import webdataset as wds
from torchcodec.decoders import AudioDecoder

from ups_challenge.utils import LimitedDataset


def decode_audio_chunk(sample, target_sr=16000, chunk_sec=5.0):
    """Decode a single random chunk from an MP3 file as a raw numpy array."""
    mp3_bytes, key, url = sample
    chunk_samples = int(chunk_sec * target_sr)

    try:
        decoder = AudioDecoder(source=mp3_bytes, sample_rate=target_sr, num_channels=1)
        duration = decoder.metadata.duration_seconds_from_header
    except Exception:
        return None

    if duration < chunk_sec:
        return None

    max_start = max(0.0, duration - chunk_sec)
    start = random.uniform(0.0, max_start)

    try:
        samples = decoder.get_samples_played_in_range(start, start + chunk_sec)
        chunk = samples.data.squeeze(0).numpy()
    except Exception:
        return None

    if chunk.shape[-1] < chunk_samples:
        chunk = np.pad(chunk, (0, chunk_samples - chunk.shape[-1]))

    return chunk


def split_urls(urls, eval_fraction=0.1, seed=42):
    """Randomly split shard URLs into train / eval sets."""
    rng = random.Random(seed)
    urls = list(urls)
    rng.shuffle(urls)
    n_eval = max(1, int(len(urls) * eval_fraction))
    if n_eval >= len(urls):
        return urls, urls
    return urls[n_eval:], urls[:n_eval]


def build_streaming_dataset(
    urls, chunk_sec=5.0, target_sr=16000, max_samples=None, shuffle_shards=True
):
    """Build a WebDataset that yields raw numpy audio chunks."""
    decode_fn = partial(decode_audio_chunk, target_sr=target_sr, chunk_sec=chunk_sec)
    dataset = (
        wds.WebDataset(
            urls, shardshuffle=shuffle_shards, handler=wds.handlers.ignore_and_continue
        )
        .to_tuple("mp3", "__key__", "__url__", handler=wds.handlers.ignore_and_continue)
        .map(decode_fn)
    )
    if max_samples is not None:
        dataset = LimitedDataset(dataset, max_samples)
    return dataset
