"""FastAPI 后端：句子、重要性、挖空题目、判题和复习进度。

启动：
    python -m backend.app            # 然后打开 http://127.0.0.1:8000
或：
    uvicorn backend.app:app --reload

数据来自流水线生成的 data/sentences.json、data/importance.json、data/idf.json
和 models/ 下的模型；缺少模型时仍可浏览和做填空题（没有语言模型的判题提示和干扰项排序）。
"""
from __future__ import annotations

import time
import random
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config, store
from .cloze import ClozeEngine, public_item
from .importance import score_sentences
from .review import QUALITY, ProgressStore, card_status

DAY = 86400.0
FEATURE_KEYS = ("centrality", "term_weight", "novelty", "position")


class AppState:
    """启动时加载的全部数据。测试时可以用临时目录里的文件构造它。"""

    def __init__(self) -> None:
        self.ready = False
        self.error = ""
        self.now = time.time  # 可注入的时钟，测试里可以替换
        self.book = ""
        self.stats: dict = {}
        self.chapters: list[dict] = []
        self.sentences: list[dict] = []
        self.by_id: dict[int, dict] = {}
        self.trainable_ids: list[int] = []
        self.clozable_ids: set[int] = set()
        self.importance: dict[int, dict] = {}
        self.study_order: list[int] = []
        self.features: list[str] = []
        self.weights: dict[str, float] = {}
        self.model_meta: dict = {"loaded": False}
        self.engine: ClozeEngine | None = None
        self.progress: ProgressStore | None = None

    def load(
        self,
        sentences_path: Path | str | None = None,
        importance_path: Path | str | None = None,
        idf_path: Path | str | None = None,
        checkpoint: Path | str | None = None,
        tokenizer_path: Path | str | None = None,
        progress_path: Path | str | None = None,
        user_dict: Path | str | None = None,
    ) -> None:
        sentences_path = sentences_path or config.SENTENCES_PATH
        try:
            book = store.load_sentences(sentences_path)
        except FileNotFoundError:
            self.ready = False
            self.error = "还没有句子数据，请先运行：python -m backend.prepare"
            return

        self.book = book.get("book", "")
        self.stats = book.get("stats", {})
        self.chapters = book.get("chapters", [])
        self.sentences = book["sentences"]
        self.by_id = {s["id"]: s for s in self.sentences}
        self.trainable_ids = [s["id"] for s in self.sentences if s.get("trainable")]

        checkpoint = checkpoint or config.CHECKPOINT_PATH
        tokenizer_path = tokenizer_path or config.TOKENIZER_PATH
        try:
            scorer = store.load_scorer(checkpoint, tokenizer_path)
        except Exception as exc:  # 模型文件损坏等情况下退回无模型模式
            scorer = None
            self.model_meta = {"loaded": False, "error": str(exc)}
        if scorer is not None:
            meta = torch.load(checkpoint, map_location="cpu", weights_only=True).get("meta", {})
            self.model_meta = {
                "loaded": True,
                "block_size": scorer.block_size,
                "vocab": scorer.tokenizer.vocab_size,
                "device": scorer.device_label,
                **{k: meta.get(k) for k in ("epoch", "val_loss", "params", "train_tokens", "val_tokens")},
            }

        importance = store.load_importance(importance_path or config.IMPORTANCE_PATH)
        idf, df, tf = store.load_idf(idf_path or config.IDF_PATH)
        if importance is None or not idf:
            # 还没有离线打分的结果：先用不含语言模型的特征现场算一遍
            result = score_sentences(self.sentences, scorer=None)
            idf, df, tf = result["idf"], result["df"], result["tf"]
            importance = result
        self.features = importance.get("features", [])
        self.weights = importance.get("weights", {})
        self.importance = {item["id"]: item for item in importance.get("items", [])}
        self.study_order = sorted(
            self.trainable_ids, key=lambda i: self.importance.get(i, {}).get("study_rank", 1 << 30)
        )

        self.progress = ProgressStore(
            progress_path or config.PROGRESS_PATH, valid_ids=set(self.trainable_ids)
        )
        self.engine = ClozeEngine(
            self.sentences,
            idf,
            df,
            tf,
            scorer=scorer,
            user_dict=user_dict or config.USER_DICT_PATH,
        )
        self.clozable_ids = {
            sid for sid in self.trainable_ids if self.engine.has_candidates(sid)
        }
        self.ready = True
        self.error = ""


class ClozeRequest(BaseModel):
    sentence_ids: list[int] = Field(min_length=1, max_length=50)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    mode: Literal["input", "choice"] = "input"
    n_blanks: int = Field(default=0, ge=0, le=10)


class CheckRequest(BaseModel):
    key: str
    answers: list[str] = Field(default_factory=list, max_length=20)


class ReviewRequest(BaseModel):
    sentence_id: int
    quality: Literal["again", "hard", "good", "easy"]


class QuizSpan(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class QuizClozeRequest(BaseModel):
    sentence_id: int
    spans: list[QuizSpan] = Field(min_length=1, max_length=200)
    mode: Literal["input", "choice"] = "input"


def _require_ready(data: AppState) -> None:
    if not data.ready or data.engine is None or data.progress is None:
        raise HTTPException(status_code=503, detail=data.error or "数据尚未加载")


def _progress(data: AppState, now: float) -> dict:
    stats = data.progress.stats(now)
    return {**stats, "new": len(data.trainable_ids) - stats["reviewed"]}


def _brief(data: AppState, sentence_id: int, now: float) -> dict:
    s = data.by_id[sentence_id]
    imp = data.importance.get(sentence_id, {})
    card = data.progress.get(sentence_id)
    return {
        "id": sentence_id,
        "text": s["text"],
        "kind": s["kind"],
        "chapter": s["chapter"],
        "chapter_title": s["chapter_title"],
        "section_title": s["section_title"],
        "subsection": s.get("subsection", ""),
        "score": imp.get("score"),
        "study_rank": imp.get("study_rank"),
        "features": {k: imp.get(k) for k in FEATURE_KEYS},
        "status": card_status(card),
        "due_in_days": round((card["due"] - now) / DAY, 2) if card else None,
    }


def get_state(request: Request) -> AppState:
    return request.app.state.data


def create_app(data: AppState | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if data is None:
            app.state.data = AppState()
            app.state.data.load()
        else:
            app.state.data = data
        yield

    app = FastAPI(title="背书工具", version="1.0", lifespan=lifespan)

    @app.get("/api/health")
    def health(data: AppState = Depends(get_state)) -> dict:
        return {
            "status": "ok" if data.ready else "not_ready",
            "error": data.error,
            "sentences": len(data.trainable_ids),
            "model": bool(data.model_meta.get("loaded")),
            "device": data.model_meta.get("device"),
        }

    @app.get("/api/book")
    def book(data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        now = data.now()
        return {
            "book": data.book,
            "total": len(data.trainable_ids),
            "chapters": data.chapters,
            "stats": data.stats,
            "features": data.features,
            "weights": data.weights,
            "model": data.model_meta,
            "progress": _progress(data, now),
        }

    @app.get("/api/sentences")
    def list_sentences(
        order: Literal["study", "importance", "book"] = "study",
        chapter: int | None = None,
        q: str = "",
        status: Literal["all", "new", "learning", "mastered", "due"] = "all",
        limit: int = Query(20, ge=1, le=200),
        offset: int = Query(0, ge=0),
        data: AppState = Depends(get_state),
    ) -> dict:
        _require_ready(data)
        now = data.now()
        if order == "study":
            ids = data.study_order
        elif order == "importance":
            ids = sorted(
                data.trainable_ids, key=lambda i: -data.importance.get(i, {}).get("score", 0.0)
            )
        else:
            ids = data.trainable_ids
        if chapter is not None:
            ids = [i for i in ids if data.by_id[i]["chapter"] == chapter]
        needle = q.strip().lower()
        if needle:
            ids = [i for i in ids if needle in data.by_id[i]["text"].lower()]
        if status != "all":
            def matches(sentence_id: int) -> bool:
                card = data.progress.get(sentence_id)
                if status == "due":
                    return card is not None and card.get("due", 0.0) <= now
                return card_status(card) == status

            ids = [i for i in ids if matches(i)]
        page = ids[offset:offset + limit]
        return {
            "total": len(ids),
            "offset": offset,
            "items": [_brief(data, i, now) for i in page],
        }

    @app.get("/api/sentences/{sentence_id}")
    def sentence_detail(sentence_id: int, data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        if sentence_id not in data.by_id:
            raise HTTPException(status_code=404, detail="没有这个句子")
        now = data.now()
        s = data.by_id[sentence_id]
        imp = data.importance.get(sentence_id, {})
        prev_id = data.engine.prev_id.get(sentence_id)
        next_id = data.engine.next_id.get(sentence_id)
        similar = None
        other = imp.get("most_similar")
        if other is not None and other in data.by_id and imp.get("max_sim", 0.0) >= 0.5:
            similar = {
                "id": other,
                "text": data.by_id[other]["text"],
                "similarity": imp.get("max_sim"),
            }
        return {
            **_brief(data, sentence_id, now),
            "line": s.get("line"),
            "position": s.get("position"),
            "block": s.get("block"),
            "mean_nll": imp.get("mean_nll"),
            "max_sim": imp.get("max_sim"),
            "similar": similar,
            "prev": data.by_id[prev_id]["text"] if prev_id is not None else "",
            "next": data.by_id[next_id]["text"] if next_id is not None else "",
        }

    @app.post("/api/cloze")
    def make_cloze(req: ClozeRequest, data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        items, skipped = [], []
        for sentence_id in req.sentence_ids:
            try:
                item = data.engine.generate(
                    sentence_id, req.difficulty, req.mode, req.n_blanks
                )
            except KeyError:
                skipped.append({"sentence_id": sentence_id, "reason": "没有这个句子"})
                continue
            except ValueError as exc:
                skipped.append({"sentence_id": sentence_id, "reason": str(exc)})
                continue
            if not item["blanks"]:
                skipped.append({"sentence_id": sentence_id, "reason": "这句话里没有适合挖空的词"})
            else:
                items.append(public_item(item))
        return {"items": items, "skipped": skipped}

    @app.post("/api/cloze/check")
    def check_cloze(req: CheckRequest, data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        try:
            return data.engine.check(req.key, req.answers)
        except KeyError:
            raise HTTPException(status_code=404, detail="题目不存在或参数不对")

    # ---------- 背题模式：只读句子和出题，绝不读写复习进度 ----------

    def quiz_payload(data: AppState, sentence_id: int) -> dict:
        s = data.by_id.get(sentence_id)
        if s is None:
            raise HTTPException(status_code=404, detail="没有这个句子")
        if not s.get("trainable"):
            raise HTTPException(status_code=400, detail="这一条不是可背诵的句子")
        prev_id = data.engine.prev_id.get(sentence_id)
        next_id = data.engine.next_id.get(sentence_id)
        return {
            **_brief(data, sentence_id, data.now()),
            "tokens": data.engine.token_importance(sentence_id),
            "prev_id": prev_id,
            "next_id": next_id,
            "prev": data.by_id[prev_id]["text"] if prev_id is not None else "",
            "next": data.by_id[next_id]["text"] if next_id is not None else "",
        }

    @app.get("/api/quiz/random")
    def quiz_random(
        exclude: int | None = None, data: AppState = Depends(get_state)
    ) -> dict:
        _require_ready(data)
        candidates = list(data.trainable_ids)
        if exclude is not None and len(candidates) > 1:
            candidates = [i for i in candidates if i != exclude]
        if not candidates:
            raise HTTPException(status_code=400, detail="还没有可背诵的句子")
        return quiz_payload(data, random.choice(candidates))

    @app.get("/api/quiz/{sentence_id}")
    def quiz_sentence(sentence_id: int, data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        return quiz_payload(data, sentence_id)

    @app.post("/api/quiz/cloze")
    def quiz_cloze(req: QuizClozeRequest, data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        try:
            item = data.engine.generate_custom(
                req.sentence_id,
                [span.model_dump() for span in req.spans],
                req.mode,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="没有这个句子")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return public_item(item)

    @app.post("/api/quiz/check")
    def quiz_check(req: CheckRequest, data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        try:
            return data.engine.check(req.key, req.answers)
        except KeyError:
            raise HTTPException(status_code=404, detail="题目不存在或参数不对")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/queue")
    def queue(
        limit: int = Query(20, ge=1, le=100),
        order: Literal["study", "book"] = "study",
        data: AppState = Depends(get_state),
    ) -> dict:
        """下一轮要练的句子：先到期复习的，再按学习顺序（或书本顺序）补新的。"""
        _require_ready(data)
        now = data.now()
        due = [i for i in data.progress.due_ids(now) if i in data.clozable_ids]
        items = [{"sentence_id": i, "reason": "due"} for i in due[:limit]]
        if len(items) < limit:
            seen = data.progress.reviewed_ids()
            new_order = data.study_order if order == "study" else data.trainable_ids
            for sentence_id in new_order:
                if sentence_id not in seen and sentence_id in data.clozable_ids:
                    items.append({"sentence_id": sentence_id, "reason": "new"})
                    if len(items) >= limit:
                        break
        return {"items": items, "due_count": len(due), "progress": _progress(data, now)}

    @app.post("/api/review")
    def review(req: ReviewRequest, data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        if req.sentence_id not in data.by_id:
            raise HTTPException(status_code=404, detail="没有这个句子")
        now = data.now()
        card = data.progress.review(req.sentence_id, QUALITY[req.quality], now)
        return {
            "card": card,
            "status": card_status(card),
            "progress": _progress(data, now),
        }

    @app.get("/api/progress")
    def progress(data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        return _progress(data, data.now())

    @app.post("/api/progress/reset")
    def reset_progress(data: AppState = Depends(get_state)) -> dict:
        _require_ready(data)
        data.progress.reset()
        return _progress(data, data.now())

    @app.post("/api/reload")
    def reload(data: AppState = Depends(get_state)) -> dict:
        data.load()
        return health(data)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        path = config.FRONTEND_DIR / "index.html"
        if not path.exists():
            raise HTTPException(status_code=404, detail="前端文件不存在")
        return FileResponse(path, media_type="text/html; charset=utf-8")

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
