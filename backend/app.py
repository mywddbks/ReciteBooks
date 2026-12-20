"""FastAPI 后端：登录、多书籍、句子、挖空题目、判题和按用户保存的复习进度。

启动：
    python -m backend.app            # 然后打开 http://127.0.0.1:6000
或：
    uvicorn backend.app:app --port 6000

数据来自每本书各自的数据目录（sentences.json、importance.json、idf.json 与 models/）。
用户、会话、书籍目录和各用户进度保存在 data/app.db（SQLite）里。
"""
from __future__ import annotations

import hashlib
import random
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config, store
from .cloze import ClozeEngine, public_item
from .database import Database
from .importance import score_sentences
from .review import QUALITY, DatabaseProgressStore, card_status

DAY = 86400.0
FEATURE_KEYS = ("centrality", "term_weight", "novelty", "position")
SESSION_COOKIE = "memorize_session"
SESSION_TTL = 30 * DAY


class BookData:
    """单本书的内存数据（句子、模型、重要性、挖空引擎）。"""

    def __init__(self, book_id: str = "", name: str = "") -> None:
        self.book_id = book_id
        self.name = name
        self.ready = False
        self.error = ""
        self.book = ""
        self.train_book = ""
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

    def _reset(self) -> None:
        self.ready = False
        self.error = ""
        self.book = ""
        self.train_book = ""
        self.stats = {}
        self.chapters = []
        self.sentences = []
        self.by_id = {}
        self.trainable_ids = []
        self.clozable_ids = set()
        self.importance = {}
        self.study_order = []
        self.features = []
        self.weights = {}
        self.model_meta = {"loaded": False}
        self.engine = None

    def load(
        self,
        sentences_path: Path | str | None = None,
        importance_path: Path | str | None = None,
        idf_path: Path | str | None = None,
        checkpoint: Path | str | None = None,
        tokenizer_path: Path | str | None = None,
        user_dict: Path | str | None = None,
    ) -> None:
        self._reset()
        sentences_path = sentences_path or config.SENTENCES_PATH
        try:
            book = store.load_sentences(sentences_path)
        except FileNotFoundError:
            self.error = "还没有句子数据，请先运行：python -m backend.prepare"
            return
        except Exception as exc:  # 损坏的 JSON 等
            self.error = f"读取句子数据失败：{exc}"
            return

        self.book = book.get("book", "")
        self.train_book = book.get("train_book") or self.book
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
            try:
                meta = torch.load(checkpoint, map_location="cpu", weights_only=True).get("meta", {})
            except Exception:
                meta = {}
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


class AppState:
    """应用状态：数据库 + 按需加载、按书籍 id 缓存的内存数据。"""

    def __init__(
        self,
        db_path: Path | str | None = None,
        default_data_dir: Path | str | None = None,
        default_model_dir: Path | str | None = None,
        default_book_id: str | None = None,
        default_book_name: str | None = None,
        now=None,
    ) -> None:
        self.db = Database(db_path or config.APP_DB_PATH)
        data_dir = Path(default_data_dir).expanduser().resolve() if default_data_dir else config.DATA_DIR
        model_dir = Path(default_model_dir).expanduser().resolve() if default_model_dir else config.MODEL_DIR
        self.db.ensure_default_book(
            default_book_id or config.DEFAULT_BOOK_ID,
            default_book_name or config.DEFAULT_BOOK_NAME,
            data_dir,
            model_dir,
        )
        self.now = now or time.time  # 可注入的时钟，测试里可以替换
        self._books: dict[str, BookData] = {}
        self._lock = threading.RLock()

    def _load_record(self, record: dict) -> BookData:
        data_dir = Path(record["data_dir"])
        model_dir = Path(record["model_dir"])
        runtime = BookData(book_id=record["id"], name=record["name"])
        runtime.load(
            sentences_path=data_dir / "sentences.json",
            importance_path=data_dir / "importance.json",
            idf_path=data_dir / "idf.json",
            checkpoint=model_dir / "tinygpt.pt",
            tokenizer_path=model_dir / "tokenizer.json",
            user_dict=data_dir / "user_dict.txt",
        )
        return runtime

    def get_book(self, book_id: str) -> BookData:
        with self._lock:
            runtime = self._books.get(book_id)
            if runtime is not None:
                return runtime
            record = self.db.get_book(book_id)
            if record is None:
                raise KeyError(book_id)
            runtime = self._load_record(record)
            self._books[book_id] = runtime
            return runtime

    def reload_book(self, book_id: str) -> BookData:
        with self._lock:
            record = self.db.get_book(book_id)
            if record is None:
                raise KeyError(book_id)
            runtime = self._load_record(record)
            self._books[book_id] = runtime
            return runtime

    def active_book(self, user_id: int) -> dict:
        user = self.db.get_user(user_id)
        if user is None:
            raise KeyError(user_id)
        book_id = user.get("active_book_id")
        record = self.db.get_book(book_id) if book_id else None
        if record is None:
            books = self.db.list_books()
            if not books:
                raise RuntimeError("数据库里还没有登记任何书籍")
            record = books[0]
            self.db.set_active_book(user_id, record["id"])
        return record


@dataclass
class BookContext:
    state: AppState
    user: dict
    record: dict
    book: BookData
    progress: DatabaseProgressStore


class LoginRequest(BaseModel):
    username: str


class BookSelectRequest(BaseModel):
    book_id: str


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


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def get_state(request: Request) -> AppState:
    return request.app.state.data


def _optional_user(request: Request, data: AppState) -> dict | None:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    return data.db.get_session_user(_token_hash(token), data.now())


def get_current_user(
    request: Request, data: AppState = Depends(get_state)
) -> dict:
    user = _optional_user(request, data)
    if user is None:
        raise HTTPException(status_code=401, detail="请先登录")
    return user


def get_context(
    data: AppState = Depends(get_state),
    user: dict = Depends(get_current_user),
) -> BookContext:
    record = data.active_book(user["id"])
    runtime = data.get_book(record["id"])
    if not runtime.ready or runtime.engine is None:
        raise HTTPException(status_code=503, detail=runtime.error or "数据尚未加载")
    progress = DatabaseProgressStore(
        data.db, user["id"], record["id"], valid_ids=set(runtime.trainable_ids)
    )
    return BookContext(data, user, record, runtime, progress)


def _progress(ctx: BookContext, now: float) -> dict:
    stats = ctx.progress.stats(now)
    return {**stats, "new": len(ctx.book.trainable_ids) - stats["reviewed"]}


def _brief(ctx: BookContext, sentence_id: int, now: float) -> dict:
    s = ctx.book.by_id[sentence_id]
    imp = ctx.book.importance.get(sentence_id, {})
    card = ctx.progress.get(sentence_id)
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


def _book_payload(ctx: BookContext) -> dict:
    now = ctx.state.now()
    return {
        "book": ctx.record["name"],
        "book_id": ctx.record["id"],
        "source_book": ctx.book.book,
        "train_book": ctx.book.train_book,
        "total": len(ctx.book.trainable_ids),
        "chapters": ctx.book.chapters,
        "stats": ctx.book.stats,
        "features": ctx.book.features,
        "weights": ctx.book.weights,
        "model": ctx.book.model_meta,
        "progress": _progress(ctx, now),
    }


def _validate_username(raw: str) -> str:
    name = (raw or "").strip()
    if not name:
        raise HTTPException(status_code=422, detail="用户名不能为空")
    if len(name) > 32:
        raise HTTPException(status_code=422, detail="用户名最多 32 个字符")
    if any(ord(ch) < 32 for ch in name):
        raise HTTPException(status_code=422, detail="用户名包含非法字符")
    return name


def create_app(data: AppState | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if data is None:
            app.state.data = AppState()
        else:
            app.state.data = data
        yield

    app = FastAPI(title="背书工具", version="2.0", lifespan=lifespan)

    # ---------- 登录与会话 ----------

    @app.post("/api/auth/login")
    def login(
        req: LoginRequest,
        response: Response,
        data: AppState = Depends(get_state),
    ) -> dict:
        name = _validate_username(req.username)
        now = data.now()
        user = data.db.get_or_create_user(name, now)
        token = secrets.token_urlsafe(32)
        data.db.create_session(_token_hash(token), user["id"], now, now + SESSION_TTL)
        response.set_cookie(
            SESSION_COOKIE, token, max_age=int(SESSION_TTL), httponly=True, samesite="lax", path="/"
        )
        return {"user": {"id": user["id"], "username": user["username"]}}

    @app.post("/api/auth/logout")
    def logout(
        request: Request,
        response: Response,
        data: AppState = Depends(get_state),
    ) -> dict:
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            data.db.delete_session(_token_hash(token))
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"ok": True}

    @app.get("/api/auth/me")
    def me(user: dict = Depends(get_current_user), data: AppState = Depends(get_state)) -> dict:
        record = data.active_book(user["id"])
        return {
            "user": {"id": user["id"], "username": user["username"]},
            "book_id": record["id"],
            "book_name": record["name"],
        }

    # ---------- 健康检查与书籍切换 ----------

    @app.get("/api/health")
    def health(request: Request, data: AppState = Depends(get_state)) -> dict:
        books = data.db.list_books()
        user = _optional_user(request, data)
        if user is None:
            return {
                "status": "ok",
                "error": "",
                "database": True,
                "books": len(books),
                "sentences": None,
                "model": False,
                "device": None,
            }
        record = data.active_book(user["id"])
        runtime = data.get_book(record["id"])
        return {
            "status": "ok" if runtime.ready else "not_ready",
            "error": runtime.error,
            "database": True,
            "books": len(books),
            "sentences": len(runtime.trainable_ids),
            "model": bool(runtime.model_meta.get("loaded")),
            "device": runtime.model_meta.get("device"),
            "book_id": record["id"],
            "book": record["name"],
            "username": user["username"],
        }

    @app.get("/api/books")
    def books(user: dict = Depends(get_current_user), data: AppState = Depends(get_state)) -> dict:
        current = data.active_book(user["id"])
        items = []
        for record in data.db.list_books():
            available = (Path(record["data_dir"]) / "sentences.json").exists()
            items.append(
                {
                    "id": record["id"],
                    "name": record["name"],
                    "available": available,
                    "current": record["id"] == current["id"],
                }
            )
        return {"books": items, "current": current["id"]}

    @app.post("/api/books/select")
    def select_book(
        req: BookSelectRequest,
        user: dict = Depends(get_current_user),
        data: AppState = Depends(get_state),
    ) -> dict:
        record = data.db.get_book(req.book_id)
        if record is None:
            raise HTTPException(status_code=404, detail="没有这本书")
        runtime = data.get_book(record["id"])
        if not runtime.ready:
            raise HTTPException(status_code=503, detail=runtime.error or "书籍数据不可用")
        data.db.set_active_book(user["id"], record["id"])
        return {"current": record["id"], "name": record["name"]}

    @app.get("/api/book")
    def book(ctx: BookContext = Depends(get_context)) -> dict:
        return _book_payload(ctx)

    @app.post("/api/reload")
    def reload(ctx: BookContext = Depends(get_context), data: AppState = Depends(get_state)) -> dict:
        runtime = data.reload_book(ctx.record["id"])
        return {
            "status": "ok" if runtime.ready else "not_ready",
            "error": runtime.error,
            "sentences": len(runtime.trainable_ids),
            "model": bool(runtime.model_meta.get("loaded")),
            "device": runtime.model_meta.get("device"),
        }

    # ---------- 句子与重要性 ----------

    @app.get("/api/sentences")
    def list_sentences(
        order: Literal["study", "importance", "book"] = "study",
        chapter: int | None = None,
        q: str = "",
        status: Literal["all", "new", "learning", "mastered", "due"] = "all",
        limit: int = Query(20, ge=1, le=200),
        offset: int = Query(0, ge=0),
        ctx: BookContext = Depends(get_context),
    ) -> dict:
        now = ctx.state.now()
        runtime = ctx.book
        if order == "study":
            ids = runtime.study_order
        elif order == "importance":
            ids = sorted(
                runtime.trainable_ids,
                key=lambda i: -runtime.importance.get(i, {}).get("score", 0.0),
            )
        else:
            ids = runtime.trainable_ids
        if chapter is not None:
            ids = [i for i in ids if runtime.by_id[i]["chapter"] == chapter]
        needle = q.strip().lower()
        if needle:
            ids = [i for i in ids if needle in runtime.by_id[i]["text"].lower()]
        if status != "all":
            def matches(sentence_id: int) -> bool:
                card = ctx.progress.get(sentence_id)
                if status == "due":
                    return card is not None and card.get("due", 0.0) <= now
                return card_status(card) == status

            ids = [i for i in ids if matches(i)]
        page = ids[offset:offset + limit]
        return {
            "total": len(ids),
            "offset": offset,
            "items": [_brief(ctx, i, now) for i in page],
        }

    @app.get("/api/sentences/{sentence_id}")
    def sentence_detail(
        sentence_id: int, ctx: BookContext = Depends(get_context)
    ) -> dict:
        runtime = ctx.book
        if sentence_id not in runtime.by_id:
            raise HTTPException(status_code=404, detail="没有这个句子")
        now = ctx.state.now()
        s = runtime.by_id[sentence_id]
        imp = runtime.importance.get(sentence_id, {})
        prev_id = runtime.engine.prev_id.get(sentence_id)
        next_id = runtime.engine.next_id.get(sentence_id)
        similar = None
        other = imp.get("most_similar")
        if other is not None and other in runtime.by_id and imp.get("max_sim", 0.0) >= 0.5:
            similar = {
                "id": other,
                "text": runtime.by_id[other]["text"],
                "similarity": imp.get("max_sim"),
            }
        return {
            **_brief(ctx, sentence_id, now),
            "line": s.get("line"),
            "position": s.get("position"),
            "block": s.get("block"),
            "mean_nll": imp.get("mean_nll"),
            "max_sim": imp.get("max_sim"),
            "similar": similar,
            "prev": runtime.by_id[prev_id]["text"] if prev_id is not None else "",
            "next": runtime.by_id[next_id]["text"] if next_id is not None else "",
        }

    # ---------- 挖空与判题 ----------

    @app.post("/api/cloze")
    def make_cloze(req: ClozeRequest, ctx: BookContext = Depends(get_context)) -> dict:
        items, skipped = [], []
        for sentence_id in req.sentence_ids:
            try:
                item = ctx.book.engine.generate(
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
    def check_cloze(req: CheckRequest, ctx: BookContext = Depends(get_context)) -> dict:
        try:
            return ctx.book.engine.check(req.key, req.answers)
        except KeyError:
            raise HTTPException(status_code=404, detail="题目不存在或参数不对")

    # ---------- 背题模式：只读句子和出题，绝不读写复习进度 ----------

    def quiz_payload(ctx: BookContext, sentence_id: int) -> dict:
        s = ctx.book.by_id.get(sentence_id)
        if s is None:
            raise HTTPException(status_code=404, detail="没有这个句子")
        if not s.get("trainable"):
            raise HTTPException(status_code=400, detail="这一条不是可背诵的句子")
        prev_id = ctx.book.engine.prev_id.get(sentence_id)
        next_id = ctx.book.engine.next_id.get(sentence_id)
        return {
            **_brief(ctx, sentence_id, ctx.state.now()),
            "tokens": ctx.book.engine.token_importance(sentence_id),
            "prev_id": prev_id,
            "next_id": next_id,
            "prev": ctx.book.by_id[prev_id]["text"] if prev_id is not None else "",
            "next": ctx.book.by_id[next_id]["text"] if next_id is not None else "",
        }

    @app.get("/api/quiz/random")
    def quiz_random(
        exclude: int | None = None, ctx: BookContext = Depends(get_context)
    ) -> dict:
        candidates = list(ctx.book.trainable_ids)
        if exclude is not None and len(candidates) > 1:
            candidates = [i for i in candidates if i != exclude]
        if not candidates:
            raise HTTPException(status_code=400, detail="还没有可背诵的句子")
        return quiz_payload(ctx, random.choice(candidates))

    @app.get("/api/quiz/{sentence_id}")
    def quiz_sentence(sentence_id: int, ctx: BookContext = Depends(get_context)) -> dict:
        return quiz_payload(ctx, sentence_id)

    @app.post("/api/quiz/cloze")
    def quiz_cloze(req: QuizClozeRequest, ctx: BookContext = Depends(get_context)) -> dict:
        try:
            item = ctx.book.engine.generate_custom(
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
    def quiz_check(req: CheckRequest, ctx: BookContext = Depends(get_context)) -> dict:
        try:
            return ctx.book.engine.check(req.key, req.answers)
        except KeyError:
            raise HTTPException(status_code=404, detail="题目不存在或参数不对")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---------- 队列、复习与进度 ----------

    @app.get("/api/queue")
    def queue(
        limit: int = Query(20, ge=1, le=100),
        order: Literal["study", "book"] = "study",
        ctx: BookContext = Depends(get_context),
    ) -> dict:
        """下一轮要练的句子：先到期复习的，再按学习顺序（或书本顺序）补新的。"""
        now = ctx.state.now()
        runtime = ctx.book
        due = [i for i in ctx.progress.due_ids(now) if i in runtime.clozable_ids]
        items = [{"sentence_id": i, "reason": "due"} for i in due[:limit]]
        if len(items) < limit:
            seen = ctx.progress.reviewed_ids()
            new_order = runtime.study_order if order == "study" else runtime.trainable_ids
            for sentence_id in new_order:
                if sentence_id not in seen and sentence_id in runtime.clozable_ids:
                    items.append({"sentence_id": sentence_id, "reason": "new"})
                    if len(items) >= limit:
                        break
        return {"items": items, "due_count": len(due), "progress": _progress(ctx, now)}

    @app.post("/api/review")
    def review(req: ReviewRequest, ctx: BookContext = Depends(get_context)) -> dict:
        if req.sentence_id not in ctx.book.by_id:
            raise HTTPException(status_code=404, detail="没有这个句子")
        now = ctx.state.now()
        card = ctx.progress.review(req.sentence_id, QUALITY[req.quality], now)
        return {
            "card": card,
            "status": card_status(card),
            "progress": _progress(ctx, now),
        }

    @app.get("/api/progress")
    def progress(ctx: BookContext = Depends(get_context)) -> dict:
        return _progress(ctx, ctx.state.now())

    @app.post("/api/progress/reset")
    def reset_progress(ctx: BookContext = Depends(get_context)) -> dict:
        ctx.progress.reset()
        return _progress(ctx, ctx.state.now())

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

    if config.PORT == 6000:
        print(
            "提示：Chrome/Edge/Firefox 通常把 6000 端口视为不安全端口（ERR_UNSAFE_PORT）；"
            "如果浏览器打不开页面，请设置 PORT=8000 后重新启动。"
        )
    uvicorn.run("backend.app:app", host="127.0.0.1", port=config.PORT)


if __name__ == "__main__":
    main()
