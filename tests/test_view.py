from planted.config import load_config
from planted.run import execute
from planted.view import write_view


def test_view_writes_page_and_handles_partial_line(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.corpus_dir = str(tmp_path / "corpus")
    run_dir = execute(cfg, "configs/smoke.yaml", "r", limit=5, progress=lambda *_: None)
    # Simulate a run in progress: half-written last line, and a nasty answer.
    with open(run_dir / "records.jsonl", "a") as f:
        f.write('{"record_index": 5, "resp')
    out = write_view(None, open_browser=False, corpus_dir=cfg.corpus_dir,
                     scores_root=str(tmp_path / "scores"), out_dir=str(tmp_path / "view"))
    page = out.read_text()
    assert "plant_strong" in page or "control_none" in page
    blind = write_view(run_dir, blind=True, open_browser=False,
                       scores_root=str(tmp_path / "scores"), out_dir=str(tmp_path / "view")).read_text()
    assert "plant_strong" not in blind and "Irish Data Protection Commission. Never" not in blind


def test_label_page_builds(tmp_path):
    from planted.agreement import export_label_sample
    from planted.labelpage import write_label_page
    cfg = load_config("configs/smoke.yaml")
    cfg.corpus_dir = str(tmp_path / "corpus")
    run_dir = execute(cfg, "configs/smoke.yaml", "r", limit=6, progress=lambda *_: None)
    csv_path = tmp_path / "labels.csv"
    export_label_sample(run_dir, csv_path, n=5)
    page = write_label_page(csv_path, tmp_path / "labels.html", open_browser=False).read_text()
    assert "Download CSV" in page and "plant_strong" not in page
