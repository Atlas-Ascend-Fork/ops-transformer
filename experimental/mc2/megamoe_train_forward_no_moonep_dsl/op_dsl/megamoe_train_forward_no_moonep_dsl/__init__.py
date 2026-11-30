"""EP8 training forward with fixed expert placement on Ascend."""

__all__ = ["get_symm_buffer_for_mega_moe_train", "mega_moe_forward"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import api

    return getattr(api, name)
