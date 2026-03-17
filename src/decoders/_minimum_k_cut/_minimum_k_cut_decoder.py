from abc import ABCMeta

from .. import Decoder


class MinimumKCutDecoder(Decoder, metaclass=ABCMeta):
    """
    A decoding algorithm or heuristic for the minimum k-cut problem.
    """
