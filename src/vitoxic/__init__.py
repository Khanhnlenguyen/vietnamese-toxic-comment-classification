"""vitoxic: phân loại bình luận độc hại tiếng Việt (clean, offensive, hate_speech, spam)."""

from .config import ID2LABEL, LABEL2ID, LABELS
from .preprocessing import normalize, tokenize

__version__ = "3.0.0"
__all__ = ["ID2LABEL", "LABEL2ID", "LABELS", "ToxicClassifier", "normalize", "tokenize"]


def __getattr__(name: str):
    # Nạp muộn để `import vitoxic` không kéo theo NumPy khi chỉ cần tiền xử lý.
    if name == "ToxicClassifier":
        from .inference import ToxicClassifier

        return ToxicClassifier
    raise AttributeError(name)
