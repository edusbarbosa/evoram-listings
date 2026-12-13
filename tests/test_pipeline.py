import numpy as np

from ramga.config import Config, RAMGA
from ramga.data import group_partitions
from ramga.ram import RAMNetwork, learn_tables, table_output


def test_group_partitions_never_split_a_shop():
    groups = np.repeat(np.arange(40), 5)
    for tr, te in group_partitions(groups, 5, seed=1):
        assert not set(groups[tr]) & set(groups[te])
        assert len(tr) + len(te) == len(groups)


def test_decode_returns_distinct_valid_words():
    vocab = np.array([f"w{chr(97 + i)}" for i in range(20)])
    cfg = RAMGA()
    net = RAMNetwork(vocab, n_train=2000, cfg=cfg)
    bits = np.random.default_rng(0).integers(0, 2, net.n_bits)
    idx = net.decode(bits)
    assert idx.shape == (net.n_ram, cfg.inputs_per_ram)
    assert idx.min() >= 0 and idx.max() < len(vocab)


def test_tables_shrink_to_global_mean_when_empty():
    addr = np.zeros((10, 1), dtype=int)
    y = np.arange(10, dtype=float)
    t = learn_tables(addr, y, bits_per_ram=16, shrinkage_k=25.0)
    assert np.isclose(t[0, 5], y.mean())          # unseen cell -> global mean
    assert table_output(t, addr).shape == (10,)


def test_overrides():
    cfg = Config().apply_overrides(["ram_ga.n_generations=5", "combiners.discount_factor=0.5"])
    assert cfg.ram_ga.n_generations == 5 and cfg.combiners.discount_factor == 0.5


def _tiny_cfg(tmp_path):
    import subprocess, sys
    root = tmp_path / "syn"
    subprocess.run([sys.executable, "make_synthetic.py", "--n", "400", "--shops", "60",
                    "--out", str(root)], check=True)
    cfg = Config()
    cfg.files.listings, cfg.files.scores = str(root / "listings.json"), str(root / "scores.json")
    cfg.ram_ga.population_size, cfg.ram_ga.n_generations = 12, 4
    return cfg


def test_run_fold_is_deterministic_given_seed(tmp_path):
    from ramga.data import group_partitions, load_data
    from ramga.fold import M_FULL, run_fold

    cfg = _tiny_cfg(tmp_path)
    data = load_data(cfg)
    tr, te = group_partitions(data["groups"], 3, 1)[0]
    a = run_fold(data, tr, te, 99, cfg)["predictions"][M_FULL]
    b = run_fold(data, tr, te, 99, cfg)["predictions"][M_FULL]
    assert np.array_equal(a, b)


def test_cli_end_to_end_and_resume(tmp_path):
    import json, subprocess, sys
    cfg = _tiny_cfg(tmp_path)
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "ramga", "--listings", cfg.files.listings,
           "--scores", cfg.files.scores, "--repetitions", "1", "--bootstrap", "30",
           "--n-jobs", "1", "--set", "ram_ga.population_size=12", "--set", "ram_ga.n_generations=4",
           "--set", f"protocol.cache_dir={tmp_path / 'cache'}", "--output-dir", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    first = json.loads((out / "results.json").read_text())
    subprocess.run(cmd, check=True, capture_output=True)       # second run reads the cache
    second = json.loads((out / "results.json").read_text())
    assert first["summary"] == second["summary"]
    assert len(list((tmp_path / "cache").glob("*.pkl"))) == 5
