"""split_episodes: seeded, reproducible, nested train/val episode splits."""

import numpy as np
import pytest

from savannah.data.dataset import split_episodes


def as_sets(train, val):
    return set(train.tolist()), set(val.tolist())


def test_fixed_val_set_is_the_same_for_every_cap():
    vals = [
        set(split_episodes(500, num_episodes=n, val_episodes=10)[1].tolist())
        for n in (50, 200, 500)
    ]
    assert vals[0] == vals[1] == vals[2]
    assert len(vals[0]) == 10


def test_train_sets_are_nested_and_disjoint_from_val():
    train50, val = as_sets(*split_episodes(500, num_episodes=50, val_episodes=10))
    train200, _ = as_sets(*split_episodes(500, num_episodes=200, val_episodes=10))
    train500, _ = as_sets(*split_episodes(500, num_episodes=500, val_episodes=10))

    assert (len(train50), len(train200), len(train500)) == (40, 190, 490)
    assert train50 < train200 < train500
    assert not (train500 & val)
    assert train500 | val == set(range(500))


def test_same_seed_same_split_and_seed_changes_it():
    a = split_episodes(500, num_episodes=50, val_episodes=10, seed=0)
    b = split_episodes(500, num_episodes=50, val_episodes=10, seed=0)
    c = split_episodes(500, num_episodes=50, val_episodes=10, seed=1)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
    assert as_sets(*a) != as_sets(*c)


def test_train_fraction_split_without_val_episodes():
    train, val = split_episodes(500, num_episodes=50, train_fraction=0.9)
    assert (len(train), len(val)) == (45, 5)
    assert not (set(train.tolist()) & set(val.tolist()))
    # Smaller caps still draw from the same seeded order.
    train_all, val_all = split_episodes(500, train_fraction=0.98)
    assert (len(train_all), len(val_all)) == (490, 10)
    assert set(train.tolist()) | set(val.tolist()) <= set(range(500))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_episodes": 0}, "out of range"),
        ({"num_episodes": 501}, "out of range"),
        ({"num_episodes": 10, "val_episodes": 10}, "leave episodes to train on"),
        ({"val_episodes": 0}, "val_episodes"),
    ],
)
def test_rejects_impossible_splits(kwargs, match):
    with pytest.raises(ValueError, match=match):
        split_episodes(500, **kwargs)
