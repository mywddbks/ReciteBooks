import json
import time

import pytest
from fastapi.testclient import TestClient

from backend.app import AppState, create_app
from backend.prepare import parse_book
from backend.review import AGAIN_DELAY


OVERRIDES = {5: {"prefix": "第一节方向", "title_len": 13}}


def write_book(data_dir, model_dir, sample_book):
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    book = parse_book(sample_book, OVERRIDES)
    (data_dir / "sentences.json").write_text(
        json.dumps(book, ensure_ascii=False), encoding="utf-8"
    )
    return book


def make_state(tmp_path, sample_book, book_name="习概", book_id="xigai"):
    write_book(tmp_path / "data", tmp_path / "models", sample_book)
    return AppState(
        db_path=tmp_path / "app.db",
        default_data_dir=tmp_path / "data",
        default_model_dir=tmp_path / "models",
        default_book_name=book_name,
        default_book_id=book_id,
    )


def login(client, username):
    res = client.post("/api/auth/login", json={"username": username})
    assert res.status_code == 200
    return res.json()


@pytest.fixture(scope="module")
def client(tmp_path_factory, sample_book):
    tmp = tmp_path_factory.mktemp("api")
    data = make_state(tmp, sample_book)
    with TestClient(create_app(data)) as c:
        login(c, "alice")
        yield c


def test_health_and_book(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["model"] is False
    assert health["sentences"] == 7
    assert health["book"] == "习概"

    book = client.get("/api/book").json()
    assert book["book"] == "习概"
    assert book["total"] == 7
    assert [c["title"] for c in book["chapters"]][0] == "导论"
    assert book["features"] == ["centrality", "term_weight", "position"]
    assert book["progress"]["new"] == 7
    assert book["model"]["loaded"] is False


def test_index_page(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "背书工具" in res.text
    assert "login-form" in res.text
    assert "s-book" in res.text


def test_auth_login_me_logout_and_required(client):
    data = client.app.state.data
    with TestClient(create_app(data)) as guest:
        assert guest.get("/api/book").status_code == 401
        assert guest.get("/api/sentences").status_code == 401
        assert guest.get("/api/progress").status_code == 401
        assert guest.get("/api/books").status_code == 401
        assert guest.get("/api/health").json()["status"] == "ok"
        assert guest.get("/api/health").json()["sentences"] is None
        assert guest.post("/api/auth/login", json={"username": "   "}).status_code == 422
        assert guest.post("/api/auth/login", json={"username": "x" * 33}).status_code == 422

        who = login(guest, "Bob")["user"]
        assert who["username"] == "Bob"
        me = guest.get("/api/auth/me").json()
        assert me["user"]["username"] == "Bob"
        assert me["book_name"] == "习概"
        # 用户名大小写不敏感，不重复创建
        again = login(guest, "bob")["user"]
        assert again["id"] == who["id"] and again["username"] == "Bob"

        assert guest.post("/api/auth/logout").status_code == 200
        assert guest.get("/api/auth/me").status_code == 401


def test_list_sentences_orders_and_filters(client):
    study = client.get("/api/sentences?order=study&limit=50").json()
    assert study["total"] == 7
    ranks = [it["study_rank"] for it in study["items"]]
    assert ranks == sorted(ranks)

    book_order = client.get("/api/sentences?order=book&limit=50").json()
    ids = [it["id"] for it in book_order["items"]]
    assert ids == sorted(ids)

    chapter1 = client.get("/api/sentences?chapter=1").json()
    assert chapter1["total"] > 0
    assert all(it["chapter"] == 1 for it in chapter1["items"])

    found = client.get("/api/sentences", params={"q": "思想"}).json()
    assert found["total"] == 1
    assert "思想" in found["items"][0]["text"]

    page = client.get("/api/sentences?order=book&limit=3&offset=3").json()
    assert len(page["items"]) == 3
    assert page["items"][0]["id"] == book_order["items"][3]["id"]

    assert client.get("/api/sentences?limit=0").status_code == 422
    assert client.get("/api/sentences?order=random").status_code == 422


def test_sentence_detail(client):
    listing = client.get("/api/sentences?order=book").json()["items"]
    first = listing[0]
    detail = client.get(f"/api/sentences/{first['id']}").json()
    assert detail["id"] == first["id"]
    assert detail["text"] == first["text"]
    assert "prev" in detail and "next" in detail
    assert detail["features"]["centrality"] is not None
    assert client.get("/api/sentences/9999").status_code == 404


def test_cloze_generate_and_check(client):
    body_ids = [it["id"] for it in client.get("/api/sentences?order=book&limit=2").json()["items"]]
    res = client.post("/api/cloze", json={"sentence_ids": body_ids, "difficulty": "easy", "mode": "input"})
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 2
    item = items[0]
    assert all("answer" not in b for b in item["blanks"])
    assert item["blanks"][0]["hint"]

    # 判题接口按 key 重新生成题目，所以不带答案也能拿到正确答案
    revealed = client.post("/api/cloze/check", json={"key": item["key"], "answers": []}).json()
    assert not revealed["all_correct"]
    answers = [r["expected"] for r in revealed["results"]]

    checked = client.post("/api/cloze/check", json={"key": item["key"], "answers": answers}).json()
    assert checked["all_correct"]
    assert checked["text"] == item["text"]
    assert checked["results"][0]["lm_delta"] is None

    assert client.post("/api/cloze/check", json={"key": "0|medium|input|0|x", "answers": []}).status_code == 404


def test_cloze_choice_and_skips(client):
    listing = client.get("/api/sentences?order=book&limit=20").json()["items"]
    ids = [it["id"] for it in listing]
    res = client.post("/api/cloze", json={"sentence_ids": ids, "mode": "choice", "difficulty": "hard"}).json()
    for item in res["items"]:
        for b in item["blanks"]:
            assert b["options"]
            assert len(set(b["options"])) == len(b["options"])

    bad = client.post(
        "/api/cloze", json={"sentence_ids": [9999, ids[0]], "difficulty": "medium"}
    ).json()
    assert bad["skipped"][0]["sentence_id"] == 9999
    assert len(bad["items"]) == 1

    assert client.post("/api/cloze", json={"sentence_ids": []}).status_code == 422
    assert client.post("/api/cloze", json={"sentence_ids": [ids[0]], "difficulty": "x"}).status_code == 422


def test_queue_review_and_progress(client):
    data = client.app.state.data
    clock = [time.time()]
    data.now = lambda: clock[0]
    client.post("/api/progress/reset")
    queue = client.get("/api/queue?limit=5").json()
    assert len(queue["items"]) == 5
    assert all(it["reason"] == "new" for it in queue["items"])
    first_id = queue["items"][0]["sentence_id"]

    # 第一次评分后变成“学习中”，1 天后到期
    res = client.post("/api/review", json={"sentence_id": first_id, "quality": "good"}).json()
    assert res["status"] == "learning"
    assert res["card"]["interval"] == 1.0
    assert res["progress"]["reviewed"] == 1
    assert res["progress"]["due"] == 0

    # “忘了”的卡片 10 分钟后才到期，现在不进入 due
    second_id = queue["items"][1]["sentence_id"]
    client.post("/api/review", json={"sentence_id": second_id, "quality": "again"})
    not_due = client.get("/api/queue?limit=5").json()
    assert all(it["reason"] == "new" for it in not_due["items"])

    # 10 分钟后到期，会排在新句子前面
    clock[0] += AGAIN_DELAY + 1
    due = client.get("/api/queue?limit=5").json()
    assert due["items"][0]["sentence_id"] == second_id
    assert due["items"][0]["reason"] == "due"
    assert first_id not in [it["sentence_id"] for it in due["items"]]

    listing = client.get("/api/sentences?status=learning").json()
    assert listing["total"] == 2
    assert client.get("/api/sentences?status=new").json()["total"] == 5
    assert client.get("/api/sentences?status=due").json()["total"] == 1

    assert client.post("/api/review", json={"sentence_id": 9999, "quality": "good"}).status_code == 404
    assert client.post("/api/review", json={"sentence_id": first_id, "quality": "perfect"}).status_code == 422

    assert client.post("/api/progress/reset").json()["reviewed"] == 0
    data.now = time.time


def test_not_ready_app(tmp_path):
    data = AppState(
        db_path=tmp_path / "app.db",
        default_data_dir=tmp_path / "missing-data",
        default_model_dir=tmp_path / "missing-model",
    )
    with TestClient(create_app(data)) as c:
        assert c.get("/api/health").json()["status"] == "ok"
        login(c, "nobody")
        assert c.get("/api/health").json()["status"] == "not_ready"
        assert c.get("/api/book").status_code == 503
        assert c.get("/api/sentences").status_code == 503
        assert c.get("/api/books").json()["books"][0]["available"] is False


def test_quiz_mode_is_read_only(client):
    data = client.app.state.data
    me = client.get("/api/auth/me").json()
    user_id, book_id = me["user"]["id"], me["book_id"]
    before = client.get("/api/progress").json()
    before_rows = data.db.load_progress_cards(user_id, book_id)

    quiz = client.get("/api/quiz/random").json()
    sid = quiz["id"]
    assert quiz["tokens"] and "".join(t["text"] for t in quiz["tokens"])
    assert all(0.0 <= t["importance"] <= 1.0 for t in quiz["tokens"])
    assert client.get(f"/api/quiz/{sid}").json()["text"] == quiz["text"]

    token = next(t for t in quiz["tokens"] if t["can_blank"])
    made = client.post(
        "/api/quiz/cloze",
        json={"sentence_id": sid, "spans": [{"start": token["start"], "end": token["end"]}]},
    )
    assert made.status_code == 200
    item = made.json()
    assert item["custom"] and item["key"].startswith("quiz|")
    assert "answer" not in item["blanks"][0]

    answers = client.post("/api/quiz/check", json={"key": item["key"], "answers": [""]}).json()
    expected = answers["results"][0]["expected"]
    assert client.post(
        "/api/quiz/check", json={"key": item["key"], "answers": [expected]}
    ).json()["all_correct"]

    # 题目参数不对：非可背诵句、残片、非 token 边界、空范围
    book = client.get("/api/book").json()
    assert book["total"] == 7
    runtime = data.get_book(book_id)
    heading = next(s for s in runtime.sentences if not s["trainable"])
    assert client.get(f"/api/quiz/{heading['id']}").status_code == 400
    assert client.post(
        "/api/quiz/cloze",
        json={"sentence_id": heading["id"], "spans": [{"start": 0, "end": 1}]},
    ).status_code == 400
    assert client.post(
        "/api/quiz/cloze",
        json={"sentence_id": sid, "spans": [{"start": 0, "end": max(1, len(quiz["text"]) + 1)}]},
    ).status_code == 400
    assert client.post(
        "/api/quiz/cloze", json={"sentence_id": sid, "spans": []}
    ).status_code == 422
    assert client.post(
        "/api/quiz/check", json={"key": "quiz|nonsense", "answers": []}
    ).status_code == 404

    # 背题模式全程不写复习进度
    assert client.get("/api/progress").json() == before
    assert data.db.load_progress_cards(user_id, book_id) == before_rows


def test_books_switch_and_progress_isolation(tmp_path, sample_book):
    data = make_state(tmp_path, sample_book)
    second_data, second_models = tmp_path / "second_data", tmp_path / "second_models"
    write_book(second_data, second_models, sample_book)
    data.db.add_book("second", "第二本书", second_data, second_models)
    data.db.add_book("missing", "缺失的书", tmp_path / "no-data", tmp_path / "no-model")

    with TestClient(create_app(data)) as c:
        login(c, "bob")
        books = c.get("/api/books").json()
        assert books["current"] == "xigai"
        assert [(b["id"], b["name"], b["available"]) for b in books["books"]] == [
            ("xigai", "习概", True),
            ("second", "第二本书", True),
            ("missing", "缺失的书", False),
        ]
        assert c.get("/api/book").json()["book"] == "习概"

        # 缺失数据的书不能切换，当前书保持不变
        assert c.post("/api/books/select", json={"book_id": "second"}).status_code == 200
        assert c.post("/api/books/select", json={"book_id": "missing"}).status_code == 503
        assert c.get("/api/auth/me").json()["book_id"] == "second"
        assert c.post("/api/books/select", json={"book_id": "nope"}).status_code == 404

        # 切回默认书，在默认书里做一张卡
        assert c.post("/api/books/select", json={"book_id": "xigai"}).status_code == 200
        c.post("/api/progress/reset")
        queue = c.get("/api/queue?limit=1").json()["items"]
        assert queue[0]["reason"] == "new"
        sid = queue[0]["sentence_id"]
        c.post("/api/review", json={"sentence_id": sid, "quality": "good"})
        assert c.get("/api/progress").json()["reviewed"] == 1

        # 第二本书的进度从零开始，并且切回后默认书进度还在
        assert c.post("/api/books/select", json={"book_id": "second"}).status_code == 200
        assert c.get("/api/book").json()["book"] == "第二本书"
        assert c.get("/api/progress").json()["reviewed"] == 0
        c.post("/api/review", json={"sentence_id": sid, "quality": "good"})
        assert c.get("/api/progress").json()["reviewed"] == 1
        assert c.post("/api/books/select", json={"book_id": "xigai"}).status_code == 200
        assert c.get("/api/progress").json()["reviewed"] == 1
        assert data.db.count_progress() == 2

        # 另一个用户的进度和当前书籍互不影响
        with TestClient(create_app(data)) as other:
            login(other, "carol")
            assert other.get("/api/auth/me").json()["book_id"] == "xigai"
            assert other.get("/api/progress").json()["reviewed"] == 0
            assert other.post("/api/books/select", json={"book_id": "second"}).status_code == 200

            # 书籍选择是按用户保存的
            assert c.get("/api/auth/me").json()["book_id"] == "xigai"
            assert other.get("/api/auth/me").json()["book_id"] == "second"

    # 重启（新 AppState 连接同一个数据库）后，用户名、当前书籍和进度都还在
    data2 = AppState(
        db_path=tmp_path / "app.db",
        default_data_dir=tmp_path / "data",
        default_model_dir=tmp_path / "models",
        default_book_name="习概",
        default_book_id="xigai",
    )
    with TestClient(create_app(data2)) as reloaded:
        login(reloaded, "bob")
        assert reloaded.get("/api/progress").json()["reviewed"] == 1
        assert reloaded.post("/api/books/select", json={"book_id": "second"}).status_code == 200
        assert reloaded.get("/api/progress").json()["reviewed"] == 1


def test_book_payload_reports_exam_and_train_books(tmp_path, sample_book):
    data_dir, model_dir = tmp_path / "data", tmp_path / "models"
    write_book(data_dir, model_dir, sample_book)
    book = json.loads((data_dir / "sentences.json").read_text(encoding="utf-8"))
    book["book"] = "exam.txt"
    book["exam_book"] = "exam.txt"
    book["train_book"] = "train.txt"
    (data_dir / "sentences.json").write_text(
        json.dumps(book, ensure_ascii=False), encoding="utf-8"
    )
    state = AppState(
        db_path=tmp_path / "app.db",
        default_data_dir=data_dir,
        default_model_dir=model_dir,
        default_book_name="习概",
        default_book_id="xigai",
    )
    with TestClient(create_app(state)) as c:
        login(c, "sources")
        payload = c.get("/api/book").json()
        assert payload["book"] == "习概"
        assert payload["source_book"] == "exam.txt"
        assert payload["train_book"] == "train.txt"
