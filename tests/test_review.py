from backend.review import AGAIN_DELAY, ProgressStore, card_status, schedule

NOW = 1_000_000.0
DAY = 86400.0


def test_schedule_again_resets():
    card = schedule({"reps": 3, "ease": 2.5, "interval": 15.0, "lapses": 0}, 1, NOW)
    assert card["reps"] == 0
    assert card["interval"] == 0.0
    assert card["due"] == NOW + AGAIN_DELAY
    assert card["lapses"] == 1


def test_schedule_good_progression():
    card = {"reps": 0, "ease": 2.5, "interval": 0.0, "lapses": 0}
    card = schedule(card, 4, NOW)
    assert card["interval"] == 1.0 and card["due"] == NOW + DAY
    card = schedule(card, 4, NOW)
    assert card["interval"] == 6.0
    card = schedule(card, 4, NOW)
    assert card["interval"] == round(6.0 * card["ease"], 1)
    assert card["reps"] == 3
    assert card_status(card) == "learning"


def test_schedule_easy_grows_faster_and_ease_floor():
    # 间隔用的是更新前的 ease，所以第一次评分后间隔相同
    easy = schedule({"reps": 3, "ease": 1.3, "interval": 30.0}, 5, NOW)
    hard = schedule({"reps": 3, "ease": 1.3, "interval": 30.0}, 3, NOW)
    assert easy["interval"] == hard["interval"] == 39.0
    # 第二次评分时 ease 的差异才体现到间隔上
    easy = schedule(easy, 5, NOW + 40 * DAY)
    hard = schedule(hard, 3, NOW + 40 * DAY)
    assert easy["interval"] > hard["interval"]
    assert hard["ease"] == 1.3
    assert card_status(easy) == "mastered"


def test_progress_store_roundtrip(tmp_path):
    path = tmp_path / "progress.json"
    store = ProgressStore(path, valid_ids={1, 2, 3})
    assert store.stats(NOW) == {"reviewed": 0, "mastered": 0, "learning": 0, "due": 0}
    store.review(1, 4, NOW)
    store.review(2, 1, NOW)
    assert store.get(1)["interval"] == 1.0
    assert store.reviewed_ids() == {1, 2}
    # “忘了”的卡片 10 分钟后才到期
    assert store.due_ids(NOW) == []
    assert store.due_ids(NOW + AGAIN_DELAY) == [2]
    # 按到期时间排序：“忘了”的卡片比 1 天后到期的卡片更早到期
    assert store.due_ids(NOW + DAY) == [2, 1]
    stats = store.stats(NOW)
    assert stats["reviewed"] == 2 and stats["due"] == 0

    reloaded = ProgressStore(path, valid_ids={1, 2, 3})
    assert reloaded.get(1) == store.get(1)

    reloaded.reset()
    assert reloaded.stats(NOW)["reviewed"] == 0
    assert ProgressStore(path).stats(NOW)["reviewed"] == 0


def test_progress_store_ignores_unknown_ids(tmp_path):
    store = ProgressStore(tmp_path / "p.json", valid_ids={1})
    store.review(99, 4, NOW)
    assert store.reviewed_ids() == set()
    assert store.stats(NOW)["reviewed"] == 0
