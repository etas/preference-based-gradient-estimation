from abc import ABCMeta

from .. import Decoder


class TSPDecoder(Decoder, metaclass=ABCMeta):
    """
    A decoding algorithm or heuristic for the travelling salesman problem (TSP).
    """
