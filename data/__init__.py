__all__ = ["AudioPreprocessor", "EmotionClipDataset", "EmotionSample", "VideoPreprocessor"]


def __getattr__(name: str):
    if name in {"EmotionClipDataset", "EmotionSample"}:
        from .datasets import EmotionClipDataset, EmotionSample

        return {"EmotionClipDataset": EmotionClipDataset, "EmotionSample": EmotionSample}[name]
    if name in {"AudioPreprocessor", "VideoPreprocessor"}:
        from .preprocess import AudioPreprocessor, VideoPreprocessor

        return {"AudioPreprocessor": AudioPreprocessor, "VideoPreprocessor": VideoPreprocessor}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
