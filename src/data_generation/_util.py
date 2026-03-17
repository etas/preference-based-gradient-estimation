
def graph_file_name(index: int) -> str:
    """
    Returns the file name of the graph with the given index in a dataset.
    This is used for datasets in which each graph is stored in a separate file.
    Only returns the base name of the file, not the entire path.
    """
    return f"graph-{index}.pt"
