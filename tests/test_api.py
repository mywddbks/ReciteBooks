import json
import time

import pytest
from fastapi.testclient import TestClient

from backend.app import AppState, create_app
from backend.prepare import parse_book
from backend.review import AGAIN_DELAY


@pytest.fixture(scope="module")
def client(tmp_path_factory, sample_book):
    tmp = tmp_path_factory.mktemp("api")
    overrides = {5: {"prefix": "第一节方向", "title_len": 13}}
    book = parse_book(sample_book, overrides)
    sentences_path = tmp / "sentences.json"
    sentences_path.write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")

    data = AppState()
    data.load(
        sentences_path=sentences_path,
        importance_path=tmp / "importance.json",
        idf_path=tmp / "idf.json",
        checkpoint=tmp / "none.pt",
        tokenizer_path=tmp / "none.json",
        progress_path=tmp / "progress.json",
    )
    assert data.ready
    with TestClient(create_app(data)) as c:
        yield c


def test_health_and_book(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["model"] is False
    assert health["sentences"] == 7

    book = client.get("/api/book").json()
    assert book["total"] == 7
    assert [c["title"] for c in book["chapters"]][0] == "导论"
    assert book["features"] == ["centrality", "term_weight", "position"]
    assert book["progress"]["new"] == 7
    assert book["model"]["loaded"] is False


def test_index_page(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "背书工具" in res.text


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


def test_not_ready_app(tmp_path):
    data = AppState()
    data.load(sentences_path=tmp_path / "missing.json")
    assert not data.ready
    with TestClient(create_app(data)) as c:
        assert c.get("/api/health").json()["status"] == "not_ready"
        assert c.get("/api/book").status_code == 503
        assert c.get("/api/sentences").status_code == 503


def test_quiz_mode_is_read_only(client):
    data = client.app.state.data
    before = client.get("/api/progress").json()
    progress_before = data.progress.path.read_text(encoding="utf-8") if data.progress.path.exists() else None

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
    heading = next(s for s in data.sentences if not s["trainable"])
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
    progress_after = data.progress.path.read_text(encoding="utf-8") if data.progress.path.exists() else None
    assert progress_after == progress_before
