import torch

from host.data import SamplePool, split_train_test


def test_split_is_disjoint_and_complete():
    train, test = split_train_test(900, 0.2, 0)
    assert len(train) == 720 and len(test) == 180
    assert set(train.tolist()).isdisjoint(test.tolist())
    assert sorted(train.tolist() + test.tolist()) == list(range(900))
    train2, test2 = split_train_test(900, 0.2, 0)
    assert torch.equal(train, train2) and torch.equal(test, test2)


def test_take_serves_each_sample_once_per_epoch():
    idx = torch.arange(1000, 1720)
    pool = SamplePool(idx, seed=0)
    served = [pool.take(100) for _ in range(7)] + [pool.take(40)]
    flat = torch.cat(served).tolist()
    assert sorted(flat[:720]) == idx.tolist()
    assert pool.epoch == 1


def test_take_larger_than_pool():
    pool = SamplePool(torch.arange(720), seed=0)
    got = pool.take(1500)
    assert len(got) == 1500 and pool.epoch == 2
    assert max(torch.bincount(got).tolist()) <= 3


def test_give_back_is_served_next():
    pool = SamplePool(torch.arange(720), seed=0)
    a = pool.take(16)
    pool.give_back(a[8:])
    assert torch.equal(pool.take(8), a[8:])


def test_state_round_trip():
    idx = torch.arange(720)
    pool = SamplePool(idx, seed=3)
    a = pool.take(30)
    pool.give_back(a[:5])
    clone = SamplePool.from_state(idx, 3, pool.state())
    assert torch.equal(pool.take(50), clone.take(50))
    assert pool.epoch == clone.epoch
