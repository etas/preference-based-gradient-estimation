from dataclasses import dataclass
import random
from typing import Optional, Literal

from ruamel.yaml import YAML, yaml_object
import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj
from typing_extensions import override

from util import convert_tsp_tour_from_node_list_to_edge_index
from ._tsp_decoder import TSPDecoder


@yaml_object(YAML())
@dataclass()
class Insertion(TSPDecoder):
    """
    Modifies the graph's edge weights based on the steering weights, then runs an insertion heuristic on the
    resulting graph.
    Specifically, the graph's edge weights are multiplied with `1 - torch.sigmoid(steering_weights)`.

    `mode` determines which version of the insertion heuristic to use
    (random insertion/nearest insertion/farthest insertion).
    """

    mode: Literal["farthest", "nearest", "random"]

    @override
    def _run(self, graph: Data, steering_weights: Optional[Tensor]) -> Tensor:
        if steering_weights is not None:
            # this should probably happen much earlier, so that i can backpropagate through the sigmoid
            # (also adjust the documentation)
            steering_weights = 1 - torch.sigmoid(steering_weights)
            modified_weights = graph.edge_attr * steering_weights
        else:
            modified_weights = graph.edge_attr

        predicted_tour_node_list = run_insertion(graph, self.mode, modified_weights)

        return convert_tsp_tour_from_node_list_to_edge_index(graph, predicted_tour_node_list)


def run_insertion(
    graph: Data,
    mode: Literal["random", "nearest", "farthest"],
    modified_weights: Tensor,
) -> Tensor:
    """
    Runs the random/farthest/nearest insertion heuristic and returns the found TSP tour as a list of node indices.

    Parameters:
    - `graph`: The input graph as a pytorch geometric Data object
    - `mode`: Which version of the insertion heuristic to use (random insertion/nearest insertion/farthest insertion)
    - `modified_weights`: The graph's edge weights

    Assumes that the graph is fully connected.

    Returns a Tensor indicating for each edge whether it's in the TSP tour. Size `[graph.num_edges]`
    """
    num_nodes = graph.num_nodes
    adj_matrix = to_dense_adj(graph.edge_index, edge_attr=modified_weights).squeeze().detach().numpy()

    if mode == "random":
        # Start with a random node
        tour = [random.randint(0, num_nodes - 1)]
    else:
        # Start with the first node
        tour = [0]
    unvisited = set(range(num_nodes)) - set(tour)

    if mode == "random":
        # Add a random node to the tour
        selected_node = random.choice(list(unvisited))
    elif mode == "farthest":
        # Find the farthest node from the starting node
        selected_node = max(unvisited, key=lambda x: adj_matrix[0, x])
    elif mode == "nearest":
        # Find the nearest node to the starting node
        selected_node = min(unvisited, key=lambda x: adj_matrix[0, x])
    else:
        raise ValueError(f'mode must be "random", "farthest", or "nearest", but was "{mode}"')
    tour.append(selected_node)
    unvisited.remove(selected_node)

    while len(unvisited) != 0:
        if mode == "random":
            # Pick a random node from the unvisited set
            selected_node = random.choice(list(unvisited))
        elif mode == "farthest":
            # Find the farthest node from any node in the tour
            selected_node = max(unvisited, key=lambda x: min(adj_matrix[x, tour_node] for tour_node in tour))
        elif mode == "nearest":
            # Find the nearest node to any node in the tour
            selected_node = min(unvisited, key=lambda x: min(adj_matrix[x, tour_node] for tour_node in tour))
        else:
            raise ValueError(f'mode must be "random", "farthest", or "nearest", but was "{mode}"')

        # Find the best place to insert the selected node
        best_position = None
        best_increase = float("inf")
        for i in range(len(tour)):
            next_i = (i + 1) % len(tour)
            increase = (adj_matrix[tour[i], selected_node] + adj_matrix[selected_node, tour[next_i]] 
                - adj_matrix[tour[i], tour[next_i]])
            if increase < best_increase:
                best_increase = increase
                best_position = next_i

        tour.insert(best_position, selected_node)
        unvisited.remove(selected_node)

    return tour
