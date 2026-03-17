from dataclasses import dataclass

from ruamel.yaml import YAML, yaml_object

from decoders import Decoder
from .._ground_truth_solver_config import GroundTruthSolverConfig
from ._solver import decoder_as_solver


@yaml_object(YAML())
@dataclass()
class DecoderAsSolverConfig(GroundTruthSolverConfig):
    """
    Fields:

    - `decoder`: The decoder that is used as solver.
    """

    decoder: Decoder

    # overriding abstract method (no type hint on purpose)
    solve = decoder_as_solver
