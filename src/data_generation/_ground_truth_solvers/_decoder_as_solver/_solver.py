# postponed evaluation of annotations (helps avoid circular import)
from __future__ import annotations
from typing import TYPE_CHECKING

from torch import Tensor
from torch_geometric.data import Data

if TYPE_CHECKING:  # avoid circular import
    from ._config import DecoderAsSolverConfig


# it's a bit excessive to have a whole file for a trivial function, but this way it's consistent with the other configs
def decoder_as_solver(config: DecoderAsSolverConfig, graph: Data) -> Tensor:
    """
    Runs the configured decoder on the given graph.
    """
    return config.decoder(graph)
