from argparse import ArgumentParser


def parse_checkpoint_path_argument() -> str:
    """
    Sets up an `argparse.ArgumentParser` with only one positional argument, `checkpoint_path`.
    Then, this argument is read from the command line and returned as a string.
    """
    arg_parser = ArgumentParser()
    arg_parser.add_argument("checkpoint_path", help="path to the checkpoint from which the model is loaded")
    args = arg_parser.parse_args()
    return args.checkpoint_path
