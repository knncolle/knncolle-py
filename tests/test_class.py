import knncolle
import numpy


def test_index_other():
    Y = numpy.random.rand(500, 20)
    built = knncolle.build_index(knncolle.VptreeParameters(), Y)
    assert knncolle.num_observations(built) == Y.shape[0]
    assert knncolle.num_dimensions(built) == Y.shape[1]
