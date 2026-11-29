import knncolle
import numpy
import tempfile
import os


def test_load_index_predefined():
    Y  = numpy.random.rand(500, 20)
    algos = [
        knncolle.VptreeParameters(),
        knncolle.KmknnParameters(),
        knncolle.ExhaustiveParameters(),
        knncolle.AnnoyParameters(),
        knncolle.HnswParameters()
    ]

    for alg in algos:
        idx = knncolle.build_index(alg, Y)
        res = knncolle.find_knn(idx, num_neighbors = 5)

        tmp = tempfile.mkdtemp()
        knncolle.save_index(idx, tmp)

        reloaded = knncolle.load_index(tmp)
        reres = knncolle.find_knn(reloaded, num_neighbors = 5)
        assert (res.index == reres.index).all()
        assert (res.distance == reres.distance).all()


def test_load_index_cosine():
    Y  = numpy.random.rand(500, 20)
    idx = knncolle.build_index(knncolle.VptreeParameters(distance="Cosine"), Y)
    res = knncolle.find_knn(idx, num_neighbors = 10)

    tmp = tempfile.mkdtemp()
    knncolle.save_index(idx, tmp)

    reloaded = knncolle.load_index(tmp)
    reres = knncolle.find_knn(reloaded, num_neighbors = 10)
    assert (res.index == reres.index).all()
    assert (res.distance == reres.distance).all()


def test_load_index_custom():
    tmp = tempfile.mkdtemp()
    with open(os.path.join(tmp, "ALGORITHM"), "w") as handle:
        handle.write("FOO")

    knncolle.register_load_index_function("FOO", lambda dir, **kwargs : { "BAR": dir })
    reloaded = knncolle.load_index(tmp)
    assert tmp == reloaded["BAR"]
