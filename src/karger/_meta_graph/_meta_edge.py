from dataclasses import dataclass

from ._meta_edge_weight import MetaEdgeWeight
from ._meta_node import MetaNode


@dataclass()
class MetaEdge:
    nodes: tuple[MetaNode, MetaNode]
    weight: MetaEdgeWeight
    steering_weight: MetaEdgeWeight
