from dataclasses import dataclass

from ruamel.yaml import YAML, yaml_object
from typing_extensions import override

from .._graph_generator_config import GraphGeneratorConfig
from ._generator import generate_tsp_graph


@yaml_object(YAML())
@dataclass()
class TSPGraphConfig(GraphGeneratorConfig):
    """
    Fields:

    - `num_nodes`: Total number of nodes in the graph.
    """

    num_nodes: int

    # overriding abstract method (no type hint on purpose)
    generate_graph = generate_tsp_graph

    @override
    def validate(self):
        """
        Every configuration is valid, so this method does nothing.
        """
        pass


if __name__ == "__main__":
    from visualise_graph import visualise_graph
    config = TSPGraphConfig(num_nodes=30)
    graph = config.generate_graph()
    visualise_graph(graph, edge_weight_exponent=-1.2)
