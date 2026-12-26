import run_plan
from run_plan import eligible, free_memory_gb


def e(name, *flags):
    return {"name": name, "flags": list(flags)}


def test_eligible_blocks_heavy_pairs_and_waits_for_parents(tmp_path, monkeypatch):
    monkeypatch.setattr(run_plan, "ROOT", tmp_path)
    (tmp_path / "auto_pre").mkdir()
    (tmp_path / "auto_pre/model.pt").write_text("")
    q = [
        e("d1", "--distill-from", "x"),
        e("d2", "--distill-from", "x"),
        e("pre", "--manifest", "a/lexical.json", "--manifest", "a/wide_pretrain.json"),
        e("pre2", "--manifest", "a/wide_pretrain_full.json"),
        e("child", "--init-backbone-from", "auto_pre/model.pt"),
    ]
    assert not eligible(q[1], q, set(), {"d1"})
    assert eligible(q[2], q, set(), {"d1"})
    assert not eligible(q[3], q, set(), {"pre"})
    assert not eligible(q[4], q, set(), {"pre"})
    assert eligible(q[4], q, {"pre"}, {"d1"})
    assert not eligible(q[0], q, {"d1"}, {})


def test_free_memory_reads_something():
    ram, commit = free_memory_gb()
    assert 0 < ram < 4096 and 0 < commit < 8192
