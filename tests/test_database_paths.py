import json

from backend import config
from backend.database import Database


def _touch_book(root, relative):
    data_dir = root / relative / "data"
    model_dir = root / relative / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "sentences.json").write_text(
        json.dumps({"book": "x", "sentences": []}, ensure_ascii=False), encoding="utf-8"
    )
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return data_dir, model_dir


def test_book_paths_are_stored_relative_to_workspace(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.setattr(config, "DEFAULT_BOOK_ID", "xigai")
    data_dir, model_dir = _touch_book(repo, "bookdata/beta")

    db = Database(tmp_path / "app.db")
    try:
        added = db.add_book("beta", "Beta", data_dir, model_dir)
        raw = db._conn.execute(
            "SELECT data_dir, model_dir FROM books WHERE id = 'beta'"
        ).fetchone()
    finally:
        db.close()

    assert raw["data_dir"] == "bookdata/beta/data"
    assert raw["model_dir"] == "bookdata/beta/models"
    assert added["data_dir"] == str(data_dir.resolve())
    assert added["model_dir"] == str(model_dir.resolve())


def test_stale_absolute_book_paths_are_relocated(tmp_path, monkeypatch):
    repo = tmp_path / "server-repo"
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.setattr(config, "DEFAULT_BOOK_ID", "xigai")
    data_dir, model_dir = _touch_book(repo, "bookdata/alpha")

    db = Database(tmp_path / "app.db")
    db._conn.execute(
        "INSERT INTO books(id, name, data_dir, model_dir, created_at) VALUES (?, ?, ?, ?, ?)",
        (
            "alpha",
            "Alpha",
            r"F:\old-machine\workspace\bookdata\alpha\data",
            r"F:\old-machine\workspace\bookdata\alpha\models",
            1.0,
        ),
    )
    db._conn.commit()
    db.close()

    migrated = Database(tmp_path / "app.db")
    try:
        book = migrated.get_book("alpha")
        raw = migrated._conn.execute(
            "SELECT data_dir, model_dir FROM books WHERE id = 'alpha'"
        ).fetchone()
    finally:
        migrated.close()

    assert raw["data_dir"] == "bookdata/alpha/data"
    assert raw["model_dir"] == "bookdata/alpha/models"
    assert book["data_dir"] == str(data_dir.resolve())
    assert book["model_dir"] == str(model_dir.resolve())


def test_default_book_follows_current_config_paths(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.setattr(config, "DEFAULT_BOOK_ID", "xigai")
    monkeypatch.setattr(config, "DATA_DIR", repo / "data")
    monkeypatch.setattr(config, "MODEL_DIR", repo / "models")

    db = Database(tmp_path / "app.db")
    db._conn.execute(
        "INSERT INTO books(id, name, data_dir, model_dir, created_at) VALUES (?, ?, ?, ?, ?)",
        ("xigai", "习概", r"F:\old-machine\workspace\data", r"F:\old-machine\workspace\models", 1.0),
    )
    db._conn.commit()
    db.close()

    migrated = Database(tmp_path / "app.db")
    try:
        book = migrated.get_book("xigai")
    finally:
        migrated.close()

    assert book["data_dir"] == str((repo / "data").resolve())
    assert book["model_dir"] == str((repo / "models").resolve())
