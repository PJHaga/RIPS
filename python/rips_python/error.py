"""Custom error types for the RIPS Python backend."""


class RIPSError(Exception):
    """Base error for all RIPS failures."""


class ModelLoadError(RIPSError):
    """Raised when a model file cannot be loaded."""


class ModelSaveError(RIPSError):
    """Raised when a model file cannot be saved."""


class DatasetError(RIPSError):
    """Raised when a dataset cannot be loaded or is invalid."""


class StageError(RIPSError):
    """Raised when a pipeline stage fails."""


class CUDAError(RIPSError):
    """Raised when CUDA is required but unavailable."""
