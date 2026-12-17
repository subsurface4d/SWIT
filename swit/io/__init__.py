"""IO layer: format backends behind one façade.

Examples
--------
>>> space, data = swit.io.read("model.h5")            # doctest: +SKIP
>>> swit.io.write("model.h5", space, tensor)          # doctest: +SKIP
>>> acq, d_obs = swit.io.read_segy("shots.sgy")       # doctest: +SKIP
"""

from swit.io.base import read, register_backend, write
from swit.io.segy import read_segy, segy_to_h5, write_segy
from swit.io.store import H5ShotStore, InMemoryShotStore, ShotStore, as_shot_store

__all__ = [
    "H5ShotStore",
    "InMemoryShotStore",
    "ShotStore",
    "as_shot_store",
    "read",
    "read_segy",
    "register_backend",
    "segy_to_h5",
    "write",
    "write_segy",
]
