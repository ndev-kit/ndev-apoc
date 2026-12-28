"""Train and batch-apply APOC classifiers in napari."""

try:
    from ._version import version as __version__
except ImportError:
    __version__ = 'unknown'

__all__ = ['ApocContainer', '__version__']


def __getattr__(name: str):
    """Load the widget on first use, so importing the package stays fast."""
    if name == 'ApocContainer':
        from ._apoc_container import ApocContainer

        return ApocContainer
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
