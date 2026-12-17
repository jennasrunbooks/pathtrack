"""PathTrack: predict an ndt7 speed test's final throughput from its first seconds.

The shared library behind the notebook, ``train.py`` and ``predict.py``. Modules
``extract`` and ``checksums`` came with plan line 4; ``data``, ``features`` and
``evaluation`` with plan line 5; ``models`` (torch, not imported by serving) with
plan line 8.
See ``docs/architecture.md``.
"""

__version__ = "0.1.0"
