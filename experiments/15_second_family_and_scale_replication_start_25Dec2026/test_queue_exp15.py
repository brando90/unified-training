from wave3.queue_exp15 import B, C, plan


def test_full_and_partial_capacity(tmp_path):
    rows = ["unrelated|N/A|1|RUNNING"] * 100
    assert list(plan(tmp_path, rows)) == []
    jobs = list(plan(tmp_path, rows[:98]))
    assert [c[2] for c in jobs] == ["--array=12", "--array=3"]
    assert [c[-1] for c in jobs] == [str(tmp_path / B), str(tmp_path / C)]
    assert [c[4] for c in jobs] == ["04:00:00", "04:00:00"]


def test_no_duplicates_or_automatic_retries(tmp_path):
    (tmp_path / "runs/interleaved_3b_lr1e-6_s1103").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/jr1-e15c_111_4.log").touch()
    jobs = list(plan(tmp_path, ["jr1-e15c|3|222_3|PENDING", "jr1-e15b|7|333_7|RUNNING"]))
    assert [c[2] for c in jobs] == ["--array=5", "--array=8,9", "--array=0,1,2"]
    assert [c[4] for c in jobs] == ["04:00:00", "06:00:00", "06:00:00"]
