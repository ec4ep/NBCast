"""Data contract of SPEC §3: frame codec, masks, split manifest, readers and datasets (mm/h, NaN = no data)."""

from .catalog import N_FRAMES, N_IN, N_OUT, STREAM, EventWindow, read_events, read_index
from .codec import T, T_inv, decode_png, decode_pred, encode_png, encode_pred
from .datasets import TrainCrops, eval_events
from .masks import ClutterConfig, MaskConfig
from .reader import EventArrays, EventReader
from .splits import TestSplitError, load_split, require_not_test

__all__ = [
    "N_FRAMES", "N_IN", "N_OUT", "STREAM", "ClutterConfig", "EventArrays", "EventReader", "EventWindow",
    "MaskConfig", "T", "T_inv", "TestSplitError", "TrainCrops", "decode_png", "decode_pred", "encode_png",
    "encode_pred", "eval_events", "load_split", "read_events", "read_index", "require_not_test",
]
