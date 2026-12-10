"""vsteg: content-adaptive video steganography with Syndrome-Trellis Codes and AES-256-GCM."""
from .core import (CapacityError, Cancelled, EmbedConfig, EmbedStats, capacity_bytes,  # noqa: F401
                   embed_luma, embed_video, extract_luma, extract_video, max_file_bytes)
from .crypto import AuthError  # noqa: F401

__version__ = "0.2.0"

# Security levels offered by the CLI and GUI: (bits per luma pixel, name, one-line advice).
LEVELS = [
    (0.05, "Maximum security", "hardest to detect; best for calm, static videos"),
    (0.1, "Recommended", "good balance of security and capacity"),
    (0.2, "Balanced", "more space; use busy, moving videos"),
    (0.4, "High capacity", "4x the space, but much easier for detectors to spot"),
]
