# postponed evaluation of annotations (helps avoid circular import)
from __future__ import annotations
from typing import TYPE_CHECKING

from torch import Tensor
from torch_geometric.data import Data

from karger import karger_stein_repeated

if TYPE_CHECKING:  # avoid circular import
    from ._config import KargerConfig


# it's a bit excessive to have a whole file for a trivial function, but this way it's consistent with the other configs
def karger_stein_with_config(config: KargerConfig, graph: Data) -> Tensor:
    karger_stein_repeated(graph, config.k, config.num_karger_runs)
