from .basic_controller import BasicMAC
from .maddpg_controller import MADDPGMAC
from .maic_controller import MAICMAC
from .non_shared_controller import NonSharedMAC

REGISTRY = {}

REGISTRY["basic_mac"] = BasicMAC
REGISTRY["non_shared_mac"] = NonSharedMAC
REGISTRY["maddpg_mac"] = MADDPGMAC
REGISTRY['maic_mac'] = MAICMAC


def _build_maic_jax_mac(*args, **kwargs):
    try:
        from .maic_jax_controller import MAICJaxMAC
    except ImportError as error:
        raise ImportError(
            "The JAX MAIC controller requires requirements-jax.txt."
        ) from error
    return MAICJaxMAC(*args, **kwargs)


REGISTRY["maic_jax_mac"] = _build_maic_jax_mac
