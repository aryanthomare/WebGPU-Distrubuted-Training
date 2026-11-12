import torch

from host.data import SamplePool, split_by_position, split_train_test
from host.models.shakespeare import windows_at


def test_split_is_disjoint_and_complete():
    train, _, test = split_train_test(900, 0.2, 0)
    assert len(train) == 720 and len(test) == 180
    assert set(train.tolist()).isdisjoint(test.tolist())
    assert sorted(train.tolist() + test.tolist()) == list(range(900))
    train2, _, test2 = split_train_test(900, 0.2, 0)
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


def test_windows_at_overlap():
    x, y, pos = windows_at("abcdefghij", 3, 2)
    assert pos.tolist() == [0, 2, 4, 6]
    chars = sorted(set("abcdefghij"))
    assert [chars[i] for i in x[1]] == list("cde") and [chars[i] for i in y[1]] == list("def")


def test_split_by_position_keeps_test_text_out_of_training():
    pos = torch.arange(0, 1000, 8)
    train, _, test = split_by_position(pos, 64, 0.1)  # L = 992 + 65 = 1057, cut = 951
    assert (pos[train] + 65 <= 951).all() and len(train) > 0
    assert (pos[test] >= 951).all() and len(test) > 0
    assert (torch.diff(pos[test]) >= 64).all()          # non-overlapping test windows
    assert set(train.tolist()).isdisjoint(test.tolist())
    train0, _, test0 = split_by_position(pos, 64, 0.0)
    assert len(test0) == 0 and len(train0) == len(pos)


def test_three_way_split_is_disjoint_and_keeps_the_old_test_set():
    train, val, test = split_train_test(100, 0.2, seed=3, val_fraction=0.1)
    assert (len(train), len(val), len(test)) == (70, 10, 20)
    assert sorted(train.tolist() + val.tolist() + test.tolist()) == list(range(100))
    old_train, none, old_test = split_train_test(100, 0.2, seed=3)
    assert len(none) == 0 and old_test.tolist() == test.tolist()
    assert old_train.tolist() == val.tolist() + train.tolist()


def test_split_by_position_orders_train_validation_test():
    pos = torch.arange(0, 4000, 8)                      # L = 4057: cut_val = 3651, cut_test = 3854 at 5% / 5%
    train, val, test = split_by_position(pos, 64, 0.05, 0.05)
    assert (pos[train] + 65 <= 3651).all() and len(train) > 0
    assert (pos[val] >= 3651).all() and (pos[val] + 65 <= 3854).all() and len(val) > 0
    assert (torch.diff(pos[val]) >= 64).all()
    assert (pos[test] >= 3854).all() and len(test) > 0
    train0, val0, test0 = split_by_position(pos, 64, 0.1)
    assert len(val0) == 0 and torch.equal(train0, split_by_position(pos, 64, 0.1, 0.0)[0])
