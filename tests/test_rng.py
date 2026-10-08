from inflation_regime.rng import make_rng


def test_same_keys_reproduce_stream() -> None:
    assert make_rng(7, 1, 2).random() == make_rng(7, 1, 2).random()


def test_different_keys_or_seed_give_different_streams() -> None:
    base = make_rng(7, 1, 2).random()
    assert make_rng(7, 1, 3).random() != base
    assert make_rng(8, 1, 2).random() != base
    assert make_rng(7).random() != base
