"""TubeSAM: training-free geometry-guided dense mask prompting for frozen SAM2/SAM3."""

__all__ = ["TubeSAM"]
__version__ = "0.2.0"


def __getattr__(name):
    # Lazy import: the geometry modules (backbone, geometry, tube) can be used and tested
    # without importing torch / the SAM backends.
    if name == "TubeSAM":
        from .pipeline import TubeSAM
        return TubeSAM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
