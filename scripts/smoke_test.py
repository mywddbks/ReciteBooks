"""对已经启动的服务做端到端冒烟测试。

只输出检查项、数量和通过/失败，不打印书籍正文。

用法：
    .\\.venv\\Scripts\\python.exe -m scripts.smoke_test --base-url http://127.0.0.1:8080
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=f"http://127.0.0.1:{config.PORT}")
    parser.add_argument("--username", default="")
    args = parser.parse_args()

    book_meta = json.loads(config.SENTENCES_PATH.read_text(encoding="utf-8"))
    sentences = book_meta["sentences"]
    by_id = {s["id"]: s for s in sentences}
    trainable_ids = {s["id"] for s in sentences if s.get("trainable")}

    client = httpx.Client(base_url=args.base_url, timeout=120.0)
    checks: list[tuple[str, bool]] = []

    def check(name: str, condition: bool) -> None:
        checks.append((name, bool(condition)))
        if not condition:
            print(f"FAIL {name}")

    try:
        # ---------- 登录与书籍接口 ----------
        anonymous = client.get("/api/book")
        check("auth/required", anonymous.status_code == 401)
        username = args.username or f"smoke_{int(time.time())}"
        login = client.post("/api/auth/login", json={"username": username})
        check("auth/login", login.status_code == 200 and login.json()["user"]["username"] == username)
        me = client.get("/api/auth/me").json()
        check("auth/me", me["user"]["username"] == username and bool(me["book_id"]))
        books = client.get("/api/books").json()
        book_ids = [b["id"] for b in books["books"]]
        check("books/list", books["current"] in book_ids and len(book_ids) >= 1)
        check("books/default_name", any(
            b["id"] == "xigai" and b["name"] == "习概" and b["available"]
            for b in books["books"]
        ))
        selected = client.post("/api/books/select", json={"book_id": books["current"]})
        check("books/select_current", selected.status_code == 200)
        check("books/select_missing", client.post(
            "/api/books/select", json={"book_id": "no-such-book"}
        ).status_code == 404)

        health = client.get("/api/health").json()
        check("health/status", health.get("status") == "ok")
        check("health/user", health.get("username") == username)
        check("health/model", health.get("model") is True)
        check("health/sentences", health.get("sentences") == len(trainable_ids))
        check("health/device", isinstance(health.get("device"), str) and bool(health.get("device")))

        book = client.get("/api/book").json()
        check("book/total", book["total"] == len(trainable_ids))
        check("book/source_book", book.get("source_book") == book_meta.get("book"))
        check(
            "book/train_book",
            book.get("train_book") == (book_meta.get("train_book") or book_meta.get("book")),
        )
        check("book/chapters", len(book["chapters"]) >= 17)
        check("book/model_loaded", book["model"]["loaded"] is True)
        check("book/weights", book["weights"] == {
            "centrality": 0.35, "term_weight": 0.25, "novelty": 0.30, "position": 0.10
        })
        status0 = book["progress"]["reviewed"]
        check("progress/baseline", isinstance(status0, int))

        listing = client.get("/api/sentences", params={"order": "study", "limit": 5}).json()
        check("sentences/list", len(listing["items"]) == 5)
        check("sentences/fields", all(
            it["features"]["centrality"] is not None
            and it["features"]["novelty"] is not None
            and it["study_rank"] is not None
            for it in listing["items"]
        ))
        ranks = [it["study_rank"] for it in listing["items"]]
        check("sentences/study_order", ranks == sorted(ranks))
        detail = client.get(f"/api/sentences/{listing['items'][0]['id']}").json()
        check("sentences/detail", detail["score"] is not None and len(detail["features"]) == 4)
        search = client.get("/api/sentences", params={"q": "人民", "limit": 3}).json()
        check("sentences/search", search["total"] > 0)

        # 清空进度，保证后面的 queue/review 结果可预期
        client.post("/api/progress/reset")

        sid = listing["items"][0]["id"]
        sentence_text = by_id[sid]["text"]
        combos = [(d, m) for d in ("easy", "medium", "hard") for m in ("input", "choice")]
        blanks_seen: list[int] = []
        for difficulty, mode in combos:
            resp = client.post("/api/cloze", json={
                "sentence_ids": [sid], "difficulty": difficulty, "mode": mode, "n_blanks": 0,
            })
            check(f"cloze/{difficulty}/{mode}/status", resp.status_code == 200)
            items = resp.json()["items"]
            check(f"cloze/{difficulty}/{mode}/item", len(items) == 1)
            item = items[0]
            blanks = item["blanks"]
            blanks_seen.append(len(blanks))
            check(f"cloze/{difficulty}/{mode}/blanks", len(blanks) >= 1)
            if mode == "choice":
                check(f"cloze/{difficulty}/{mode}/options", all(
                    b["options"] and len(b["options"]) >= 2 and "answer" not in b
                    for b in blanks
                ))
            answers = [sentence_text[b["start"]:b["end"]] for b in blanks]
            good = client.post("/api/cloze/check", json={"key": item["key"], "answers": answers}).json()
            check(
                f"cloze/{difficulty}/{mode}/correct",
                good["all_correct"] is True
                and sum(1 for r in good["results"] if r["correct"]) == len(answers),
            )
            wrong_answers = ["错误" for _ in answers]
            bad = client.post("/api/cloze/check", json={"key": item["key"], "answers": wrong_answers}).json()
            check(
                f"cloze/{difficulty}/{mode}/wrong",
                bad["all_correct"] is False
                and sum(1 for r in bad["results"] if r["correct"]) < len(answers),
            )

        queue = client.get("/api/queue", params={"limit": 5, "order": "study"}).json()
        check("queue/items", 1 <= len(queue["items"]) <= 5)
        check("queue/new", all(it["reason"] == "new" for it in queue["items"]))
        first_id = queue["items"][0]["sentence_id"]
        check("queue/trainable", first_id in trainable_ids)
        done = client.post("/api/review", json={"sentence_id": first_id, "quality": "good"}).json()
        check("review/good", done["status"] == "learning" and done["card"]["interval"] == 1.0)
        check("review/progress", done["progress"]["reviewed"] == 1 and done["progress"]["due"] == 0)

        queue2 = client.get("/api/queue", params={"limit": 100, "order": "study"}).json()
        check("queue/skip_reviewed", all(it["sentence_id"] != first_id for it in queue2["items"]))
        second_id = queue2["items"][0]["sentence_id"]
        again = client.post("/api/review", json={"sentence_id": second_id, "quality": "again"}).json()
        check("review/again_interval", again["card"]["interval"] == 0.0 and again["card"]["lapses"] == 1)
        check("review/again_not_due", again["progress"]["due"] == 0)
        queue3 = client.get("/api/queue", params={"limit": 100, "order": "study"}).json()
        check("queue/again_not_due", all(it["sentence_id"] != second_id for it in queue3["items"]))

        client.post("/api/progress/reset")
        final = client.get("/api/progress").json()
        check("progress/reset", final["reviewed"] == 0 and final["due"] == 0)

        # ---------- 背题模式：只读、任意 token 挖空、不记进度 ----------
        progress_before = client.get("/api/progress").json()
        quiz = client.get("/api/quiz/random").json()
        quiz_id = quiz["id"]
        check("quiz/random_trainable", quiz_id in trainable_ids)
        tokens = quiz["tokens"]
        check("quiz/token_fields", bool(tokens) and all(
            set(t) >= {"index", "text", "start", "end", "importance", "keyness", "level", "can_blank"}
            and 0.0 <= t["importance"] <= 1.0
            and t["level"] in (0, 1, 2, 3, 4)
            and t["start"] < t["end"]
            for t in tokens
        ))
        check("quiz/token_coverage", "".join(t["text"] for t in tokens) == quiz["text"])
        check("quiz/token_can_blank", any(t["can_blank"] for t in tokens))
        other = client.get("/api/quiz/random", params={"exclude": quiz_id}).json()
        check("quiz/random_exclude", other["id"] != quiz_id)

        again = client.get(f"/api/quiz/{quiz_id}").json()
        check("quiz/get_sentence", again["id"] == quiz_id and again["tokens"] == tokens)
        pick = next(t for t in tokens if t["can_blank"])
        custom = client.post("/api/quiz/cloze", json={
            "sentence_id": quiz_id,
            "spans": [{"start": pick["start"], "end": pick["end"]}],
            "mode": "input",
        })
        check("quiz/cloze_status", custom.status_code == 200)
        custom_item = custom.json()
        check("quiz/cloze_item", (
            custom_item["key"].startswith("quiz|")
            and len(custom_item["blanks"]) == 1
            and all("answer" not in b for b in custom_item["blanks"])
        ))
        good = client.post("/api/quiz/check", json={
            "key": custom_item["key"], "answers": [pick["text"]],
        }).json()
        check("quiz/check_correct", good["all_correct"] is True)
        bad = client.post("/api/quiz/check", json={
            "key": custom_item["key"], "answers": ["错误"],
        }).json()
        check("quiz/check_wrong", bad["all_correct"] is False)
        choice = client.post("/api/quiz/cloze", json={
            "sentence_id": quiz_id,
            "spans": [{"start": pick["start"], "end": pick["end"]}],
            "mode": "choice",
        }).json()
        check("quiz/cloze_choice", all(
            b["options"] and len(b["options"]) >= 2 and "answer" not in b
            for b in choice["blanks"]
        ))
        bad_span = client.post("/api/quiz/cloze", json={
            "sentence_id": quiz_id,
            "spans": [{"start": 0, "end": max(1, len(quiz["text"]))}],
            "mode": "input",
        })
        # 整句可能碰巧对齐且合法；这里只要求不返回 500，并且不写进度
        check("quiz/bad_span_no_500", bad_span.status_code in (200, 400, 404))
        nontrainable = next(s["id"] for s in sentences if not s.get("trainable"))
        refused = client.get(f"/api/quiz/{nontrainable}")
        check("quiz/reject_nontrainable", refused.status_code == 400)
        progress_after = client.get("/api/progress").json()
        check("quiz/read_only_progress", progress_after == progress_before)

        logout = client.post("/api/auth/logout")
        check("auth/logout", logout.status_code == 200 and client.get("/api/auth/me").status_code == 401)

        print(json.dumps({
            "checks": len(checks),
            "passed": sum(1 for _, ok in checks if ok),
            "failed": sum(1 for _, ok in checks if not ok),
            "blanks_seen": blanks_seen,
            "trainable": len(trainable_ids),
            "sentences_total": len(sentences),
        }, ensure_ascii=False))
        return 0 if all(ok for _, ok in checks) else 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
