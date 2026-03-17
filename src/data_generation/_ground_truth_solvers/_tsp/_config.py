from dataclasses import dataclass
import importlib.util

from ruamel.yaml import YAML, yaml_object

from .._ground_truth_solver_config import GroundTruthSolverConfig

# only import the concorde solver if concorde is installed (only available for linux)
if importlib.util.find_spec("concorde") is not None:
    from ._solver_concorde import concorde_solve_tsp_exact
else:
    def concorde_solve_tsp_exact(*args, **kwargs): raise ImportError('dependency "concorde" not installed')


@yaml_object(YAML())
@dataclass()
class TSPSolverConfig(GroundTruthSolverConfig):
    """
    Fields: None, because there is nothing to configure for this solver.
    """

    # overriding abstract method (no type hint on purpose)
    solve = concorde_solve_tsp_exact
