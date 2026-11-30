import knncolle
import scipy
import numpy


def test_build_index_mattress():
    p = knncolle.VptreeParameters()
    mat = scipy.sparse.rand(100, 20, 0.2).tocsr()
    dmat = mat.toarray()

    idx = knncolle.build_index(p, mat)
    res = knncolle.find_knn(idx, num_neighbors = 7)

    didx = knncolle.build_index(p, dmat)
    dres = knncolle.find_knn(didx, num_neighbors = 7)

    assert (res.index == dres.index).all()
    assert (res.distance == dres.distance).all()


def test_query_knn_mattress():
    p = knncolle.VptreeParameters()
    mat = numpy.random.rand(100, 20)
    idx = knncolle.build_index(p, mat)

    query = scipy.sparse.rand(50, 20, 0.2)
    dquery = query.toarray()

    res = knncolle.query_knn(idx, query, num_neighbors = 4)
    dres = knncolle.query_knn(idx, dquery, num_neighbors = 4)

    assert (res.index == dres.index).all()
    assert (res.distance == dres.distance).all()


def test_query_distance_mattress():
    p = knncolle.VptreeParameters()
    mat = numpy.random.rand(100, 20)
    idx = knncolle.build_index(p, mat)

    query = scipy.sparse.rand(50, 20, 0.2)
    dquery = query.toarray()

    res = knncolle.query_distance(idx, query, num_neighbors = 4)
    dres = knncolle.query_distance(idx, dquery, num_neighbors = 4)
    assert (res == dres).all()


def test_query_neighbors_mattress(helpers):
    p = knncolle.VptreeParameters()
    mat = numpy.random.rand(100, 20)
    idx = knncolle.build_index(p, mat)

    query = scipy.sparse.rand(50, 20, 0.2)
    dquery = query.toarray()

    # Scale it slightly to avoid exact equality to the median, which could
    # result in slight differences in behavior between ref_query_all and our
    # C++ code depending on the precision of the distance calculations.
    threshold = numpy.median(knncolle.find_distance(idx, num_neighbors=8)) * 1.000001

    res = knncolle.query_neighbors(idx, query, threshold = threshold)
    dres = knncolle.query_neighbors(idx, dquery, threshold = threshold)

    helpers.compare_lists(res.index, dres.index)
    helpers.compare_lists(res.distance, dres.distance)
