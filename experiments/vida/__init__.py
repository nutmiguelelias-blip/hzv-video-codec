"""Reproducible synthetic experiments using pinned VIDA Forge and Carta sources."""

__all__ = ["generate_corpus", "evaluate_y4m"]


def __getattr__(name):
    if name in __all__:
        from . import bench
        return getattr(bench, name)
    raise AttributeError(name)
