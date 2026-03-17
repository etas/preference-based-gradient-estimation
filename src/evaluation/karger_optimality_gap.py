import os
from typing import Optional

import torch
from tqdm import tqdm

from constants import TQDM_OPTIONS
from data_generation import Dataset
from karger import karger_stein_repeated
from util import sum_of_edge_weights
from ._util import optimality_gap, prepare_model


@torch.no_grad()
def evaluate_all_checkpoints_from_run(
    run_log_dir: str = "",
    dataset_name: str = "",
    num_karger_stein_runs: int = 1,
):
    dir_contents = os.listdir(run_log_dir)
    for file_name in dir_contents:
        if file_name.endswith(".pt"):
            measure_average_optimality_gap(run_log_dir + "/" + file_name, dataset_name, num_karger_stein_runs)


@torch.no_grad()
def measure_average_optimality_gap(
    checkpoint_path: Optional[str] =  None,
    dataset_name: str = "",
    num_karger_stein_runs: int = 1,
):
    """
    Runs the GNN -> Karger-Stein pipeline on the given dataset's validation set and measures the optimality gap.

    Parameters:
    - `checkpoint_path`: The path to the model to evaluate.
                         If `None` is given, the decoder (e.g. Christofides) is used without being steered by a model.
    - `dataset_name`: The name of the dataset to evaluate the model on.
                      The dataset must be in the `data/` directory, in a `.pt` file of the same name.
                      Only the validation set is used.
    - `num_karger_stein_runs`: How many times to run Karger-Stein on each graph (the best result is used).
    """
    print("Dataset:", dataset_name)
    print("Checkpoint:", checkpoint_path)

    dataset = Dataset.load(dataset_name)
    val_graphs = dataset.val_graphs
    del dataset

    if checkpoint_path is not None:
        model = prepare_model(checkpoint_path)
    else:
        model = None

    optimality_gaps = []

    for graph in tqdm(val_graphs, **TQDM_OPTIONS):
        if model is not None:
            steering_weights = 1 - torch.sigmoid(model(graph))
        else:
            steering_weights = None

        predicted_cut = karger_stein_repeated(graph, 2, num_karger_stein_runs, steering_weights, mode="test")

        minimum_cut_size = sum_of_edge_weights(graph, graph.y)
        predicted_cut_size = sum_of_edge_weights(graph, predicted_cut)

        optimality_gaps.append(optimality_gap(minimum_cut_size, predicted_cut_size))

    average_optimality_gap = sum(optimality_gaps) / len(optimality_gaps)
    print("Average optimality gap (%):", average_optimality_gap.item())


if __name__ == "__main__":
    measure_average_optimality_gap()
