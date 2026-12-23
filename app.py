# ====================================================
# プロゼ民掲示板 - バックエンドサーバー (app.py)
# Hugging Face ZeroGPU / Gradio マウント完全対応・Ver.6.5 Secret連携版
# ====================================================
import os
import re
import json
import time
import uuid
import hmac
import base64
import hashlib
import secrets
import tempfile
import threading
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, HTTPException, Request, Header
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Hugging Face Space 環境ではデフォルトで GRADIO_SSR_MODE=True になるため、
# Node.js の SSR プロキシがポート 7860 を奪わないよう import 前に無効化する
os.environ["GRADIO_SSR_MODE"] = "false"

import spaces
import gradio as gr


@spaces.GPU
def dummy_gpu_warmup():
    return "ready"


try:
    from huggingface_hub import HfApi, hf_hub_download
    HF_HUB_AVAILABLE = True
except ImportError:
    HF_HUB_AVAILABLE = False

# ====================================================
# 環境変数・設定定数（秘密情報はすべてHugging Face SpaceのSecret/変数から取得）
# ====================================================
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "").strip()
PROM_PEPPER_V2 = os.environ.get("PROM_PEPPER_V2", "default_server_pepper_change_in_env").strip()

DATA_FILE = "bbs_data.json"
GAME_DATA_FILE = "game_data.json"
JST = timezone(timedelta(hours=9))

# サーバー側モデレーション・荒らし防止設定
COOLDOWN_SECONDS = 5
MAX_NEWLINES = 30
MAX_REPEAT_CHARS = 25
MAX_ATTACHMENT_BYTES = 700 * 1024
NG_WORDS = [
    "死ね", "しね", "殺す", "ころす", "きえろ", "消えろ", "ゴミ", "カス", "氏ね",
    "エロ", "えろ", "セックス", "ちんこ", "まんこ", "おっぱい", "アダルト", "無修正",
    "グロ", "自殺", "リスカ", "爆破", "殺害"
]

app = FastAPI(title="Prozemi BBS Backend (Ver.6.5)")

# CORS設定（外部ホストからのAPI接続も許可）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

data_lock = threading.Lock()
game_lock = threading.Lock()
ip_last_post_time: Dict[str, float] = {}
active_admin_tokens: Dict[str, float] = {}  # token -> 発行タイムスタンプ

sync_state = {
    "hasUnsavedChanges": False,
    "lastSavedAt": None,
    "hfConfigured": bool(HF_HUB_AVAILABLE and HF_TOKEN and HF_DATASET_REPO),
}

GAME_META_LOWER_BETTER = {
    "typing": False,
    "memory": False,
    "guess": True,
    "reflex": True,
    "rps": False,
    "click": False,
    "slot": False,
    "quiz": False,
}


# ====================================================
# データ構造の初期化・永続化（bbs_data.json & game_data.json）
# ====================================================
def default_db_structure() -> Dict[str, Any]:
    return {
        "threads": [],
        "posts": [],
        "avatars": {},
        "subAdmins": [],
        "adminIds": [],
        "bannedIds": [],
        "ngWords": [],
        "dms": [],
        "activeUsers": {},
        "reactions": {},
        "polls": {},
        "gameScores": [],
        "coopRooms": [],
        "presence": {},
        "updatedAt": int(time.time() * 1000),
    }


def default_game_db_structure() -> Dict[str, Any]:
    return {
        "scores": {},
        "updatedAt": int(time.time() * 1000),
    }


def normalize_db(loaded: Dict[str, Any]) -> Dict[str, Any]:
    base = default_db_structure()
    if not isinstance(loaded, dict):
        return base
    # 既存キーをすべて保持しつつ、不足している基本キーを補完
    merged = dict(loaded)
    for key, default_val in base.items():
        if key not in merged or not isinstance(merged[key], type(default_val)):
            # posts は dict 形式で来る場合もあるため配列に正規化
            if key == "posts" and isinstance(merged.get("posts"), dict):
                flat_posts = []
                for tid, arr in merged["posts"].items():
                    if isinstance(arr, list):
                        for p in arr:
                            if isinstance(p, dict):
                                item = dict(p)
                                item.setdefault("threadId", tid)
                                flat_posts.append(item)
                merged["posts"] = flat_posts
            else:
                merged[key] = default_val
    return merged


def compute_content_oid(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def load_json_from_hf_or_local(filename: str, default_fn) -> Dict[str, Any]:
    if sync_state["hfConfigured"]:
        try:
            downloaded_path = hf_hub_download(
                repo_id=HF_DATASET_REPO,
                filename=filename,
                repo_type="dataset",
                token=HF_TOKEN,
            )
            with open(downloaded_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(loaded, f, ensure_ascii=False, indent=2)
            sync_state["lastSavedAt"] = int(time.time() * 1000)
            return loaded
        except Exception as e:
            print(f"[HF Load Skip: {filename}] {e}")

    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[Local Load Error: {filename}] {e}")

    return default_fn()


print("[Startup] Loading bbs_data.json ...", flush=True)
board_db = normalize_db(load_json_from_hf_or_local(DATA_FILE, default_db_structure))
print("[Startup] Loading game_data.json ...", flush=True)
game_db = load_json_from_hf_or_local(GAME_DATA_FILE, default_game_db_structure)
print("[Startup] Data load finished.", flush=True)


def save_local_json() -> None:
    board_db["updatedAt"] = int(time.time() * 1000)
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(board_db, f, ensure_ascii=False, indent=2)
    sync_state["hasUnsavedChanges"] = True


def save_local_game_json() -> None:
    if isinstance(game_db, dict):
        game_db["updatedAt"] = int(time.time() * 1000)
    with open(GAME_DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(game_db, f, ensure_ascii=False, indent=2)


def sync_file_to_hf(filename: str, data_obj: Any, lock: threading.Lock, commit_message: str) -> bool:
    if not sync_state["hfConfigured"]:
        return False

    tmp_path = None
    try:
        with lock:
            fd, tmp_path = tempfile.mkstemp(prefix="prozemi_sync_", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                json.dump(data_obj, tmp_f, ensure_ascii=False, indent=2)

        api = HfApi(token=HF_TOKEN)
        api.upload_file(
            path_or_fileobj=tmp_path,
            path_in_repo=filename,
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            commit_message=commit_message,
        )
        with data_lock:
            if filename == DATA_FILE:
                sync_state["hasUnsavedChanges"] = False
            sync_state["lastSavedAt"] = int(time.time() * 1000)
        return True
    except Exception as e:
        print(f"[HF Sync Error: {filename}] {e}")
        return False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def trigger_async_hf_sync(filename: str = DATA_FILE, message: str = "Auto-sync Prozemi BBS data") -> None:
    if not sync_state["hfConfigured"]:
        return
    if filename == GAME_DATA_FILE:
        threading.Thread(
            target=sync_file_to_hf,
            args=(GAME_DATA_FILE, game_db, game_lock, message),
            daemon=True,
        ).start()
    else:
        threading.Thread(
            target=sync_file_to_hf,
            args=(DATA_FILE, board_db, data_lock, message),
            daemon=True,
        ).start()


# ====================================================
# 認証・権限・モデレーションヘルパー
# ====================================================
def is_valid_admin_token(authorization: Optional[str]) -> bool:
    if not ADMIN_PASSWORD or not authorization or not authorization.startswith("Bearer "):
        return False
    token = authorization.replace("Bearer ", "", 1).strip()
    issued_at = active_admin_tokens.get(token)
    if not issued_at:
        return False
    if time.time() - issued_at > 86400:
        active_admin_tokens.pop(token, None)
        return False
    return True


def verify_admin_header(authorization: Optional[str]) -> None:
    if not ADMIN_PASSWORD:
        raise HTTPException(status_code=403, detail="サーバー側で ADMIN_PASSWORD が未設定です")
    if not is_valid_admin_token(authorization):
        raise HTTPException(status_code=401, detail="管理者認証が無効または期限切れです")


def is_uid_staff_server(uid: str) -> bool:
    clean = str(uid or "").strip()
    if not clean:
        return False
    if clean in [str(x).strip() for x in board_db.get("adminIds", [])]:
        return True
    for s in board_db.get("subAdmins", []):
        sid = s if isinstance(s, str) else (s.get("uid", "") if isinstance(s, dict) else "")
        if str(sid).strip() == clean:
            return True
    return False


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def validate_post_content(text: str, client_ip: str, is_admin: bool = False, skip_cooldown: bool = False) -> None:
    if not is_admin and not skip_cooldown:
        now = time.time()
        last_ts = ip_last_post_time.get(client_ip, 0)
        if now - last_ts < COOLDOWN_SECONDS:
            remain = int(COOLDOWN_SECONDS - (now - last_ts)) + 1
            raise HTTPException(
                status_code=429,
                detail=f"連投防止のため、あと {remain} 秒お待ちください。",
            )

    # [PIXEL:...], [IMG:...], [FILE:...], [POLL:...] 内の base64 文字列を誤検知しないよう除外してチェック
    cleaned_for_ng = re.sub(r"\[(PIXEL|IMG|FILE):[^\]]+\]", "", text)
    normalized = re.sub(r"\s+", "", cleaned_for_ng).lower()
    all_ng = list(NG_WORDS) + [str(w) for w in board_db.get("ngWords", []) if w]
    for word in all_ng:
        if word.lower() in normalized:
            raise HTTPException(
                status_code=400,
                detail="不適切な表現（NGワード）が含まれているため投稿できません。",
            )

    if len(re.findall(r"\r?\n", cleaned_for_ng)) > MAX_NEWLINES:
        raise HTTPException(
            status_code=400,
            detail=f"改行が多すぎます（最大 {MAX_NEWLINES} 行まで）。",
        )

    if re.search(rf"(.)\1{{{MAX_REPEAT_CHARS},}}", cleaned_for_ng):
        raise HTTPException(
            status_code=400,
            detail="同じ文字の連続スパムは投稿できません。",
        )


def now_ms() -> int:
    return int(time.time() * 1000)


# ====================================================
# リクエストモデル定義
# ====================================================
class AdminLoginReq(BaseModel):
    password: str


class BbsCreateThreadReq(BaseModel):
    id: Optional[str] = None
    title: str
    desc: Optional[str] = ""
    category: Optional[str] = "雑談"
    author: Optional[str] = "名無しプロゼ民"
    authorId: Optional[str] = ""
    avatar: Optional[str] = ""
    createdAt: Optional[int] = None


class BbsCreatePostReq(BaseModel):
    id: Optional[str] = None
    threadId: str
    name: Optional[str] = "名無しプロゼ民"
    author: Optional[str] = ""
    authorId: Optional[str] = ""
    message: str
    avatar: Optional[str] = ""
    asBot: Optional[bool] = False
    asSystem: Optional[bool] = False
    createdAt: Optional[int] = None


class BbsPollVoteReq(BaseModel):
    threadId: str
    postId: str
    optionIndex: int
    userId: str
    name: Optional[str] = "名無しプロゼ民"


class BbsDmReq(BaseModel):
    from_uid: Optional[str] = None
    fromName: Optional[str] = "名無しプロゼ民"
    to: str
    toName: Optional[str] = ""
    text: str

    model_config = {"extra": "allow"}


class BbsPresenceReq(BaseModel):
    uid: str
    name: Optional[str] = "名無しプロゼ民"
    action: Optional[str] = "オンライン在室"
    avatar: Optional[str] = ""


class BbsAvatarReq(BaseModel):
    uid: str
    name: Optional[str] = "名無しプロゼ民"
    avatar: str


class GameScoreSaveReq(BaseModel):
    game: str
    uid: str
    name: Optional[str] = "名無しプロゼ民"
    score: float
    detail: Optional[str] = ""


# ====================================================
# 基本・管理者認証 API
# ====================================================
@app.get("/api/health")
def health_check():
    return {
        "ok": True,
        "status": "awake",
        "hfConfigured": sync_state["hfConfigured"],
        "repo": HF_DATASET_REPO,
        "timestamp": now_ms(),
    }


@app.post("/api/admin/login")
def admin_login(req: AdminLoginReq):
    if not ADMIN_PASSWORD:
        raise HTTPException(status_code=403, detail="サーバー側で ADMIN_PASSWORD が未設定です")
    if not hmac.compare_digest(req.password, ADMIN_PASSWORD):
        raise HTTPException(status_code=401, detail="管理者パスワードが正しくありません")
    token = f"hf_admin_{secrets.token_hex(32)}"
    active_admin_tokens[token] = time.time()
    return {"ok": True, "adminToken": token}


@app.get("/api/admin/verify")
def admin_verify(authorization: Optional[str] = Header(None)):
    verify_admin_header(authorization)
    return {"ok": True}


@app.post("/api/admin/sync")
def admin_manual_sync(authorization: Optional[str] = Header(None)):
    verify_admin_header(authorization)
    if not sync_state["hfConfigured"]:
        raise HTTPException(
            status_code=400,
            detail="HF_TOKEN と HF_DATASET_REPO が Space の環境変数(Secret)に設定されていません",
        )
    with data_lock:
        save_local_json()
    ok_bbs = sync_file_to_hf(DATA_FILE, board_db, data_lock, "Manual sync bbs_data.json")
    ok_game = sync_file_to_hf(GAME_DATA_FILE, game_db, game_lock, "Manual sync game_data.json")
    if not ok_bbs:
        raise HTTPException(status_code=500, detail="bbs_data.json のHF保存に失敗しました")
    return {"ok": True, "bbsSynced": ok_bbs, "gameSynced": ok_game, "syncStatus": sync_state}


# ====================================================
# Ver.6.5 掲示板 API (/api/bbs/*)
# ====================================================
@app.get("/api/bbs/meta")
def get_bbs_meta():
    with data_lock:
        oid = compute_content_oid(board_db)
        return {
            "ok": True,
            "hfConfigured": sync_state["hfConfigured"],
            "repo": HF_DATASET_REPO,
            "file": DATA_FILE,
            "oid": oid,
            "updatedAt": board_db.get("updatedAt", 0),
        }


@app.get("/api/bbs/data")
def get_bbs_data(userId: Optional[str] = None):
    uid = (userId or "").strip()
    with data_lock:
        all_dms = board_db.get("dms", [])
        if uid:
            visible_dms = [
                d for d in all_dms
                if d.get("from") == uid or d.get("to") == uid
                or d.get("fromUserId") == uid or d.get("toUserId") == uid
            ]
        else:
            visible_dms = []
        return {
            "ok": True,
            "hfConfigured": sync_state["hfConfigured"],
            "threads": board_db.get("threads", []),
            "posts": board_db.get("posts", []),
            "avatars": board_db.get("avatars", {}),
            "subAdmins": board_db.get("subAdmins", []),
            "adminIds": board_db.get("adminIds", []),
            "bannedIds": board_db.get("bannedIds", []),
            "ngWords": board_db.get("ngWords", []),
            "dms": visible_dms,
            "activeUsers": board_db.get("activeUsers", {}),
            "updatedAt": board_db.get("updatedAt", 0),
            "oid": compute_content_oid(board_db),
        }


@app.post("/api/bbs/threads")
def bbs_create_thread(
    req: BbsCreateThreadReq,
    request: Request,
    authorization: Optional[str] = Header(None),
):
    title = req.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="スレッドタイトルを入力してください")

    is_admin = is_valid_admin_token(authorization) or is_uid_staff_server(req.authorId or "")
    client_ip = get_client_ip(request)
    validate_post_content(f"{title}\n{req.desc or ''}", client_ip, is_admin=is_admin)

    ts = int(req.createdAt or now_ms())
    tid = (req.id or "").strip() or f"th_{ts}_{uuid.uuid4().hex[:5]}"
    author_name = (req.author or "名無しプロゼ民").strip()[:40]
    author_id = (req.authorId or "").strip()[:64]

    new_thread = {
        "id": tid,
        "title": title[:100],
        "desc": (req.desc or "").strip()[:500],
        "category": (req.category or "雑談").strip()[:30],
        "author": author_name,
        "authorId": author_id,
        "createdAt": ts,
        "updatedAt": ts,
        "reportedBy": [],
    }

    with data_lock:
        board_db["threads"].insert(0, new_thread)
        if author_id:
            if req.avatar:
                board_db["avatars"][author_id] = req.avatar
            board_db["activeUsers"][author_id] = {
                "uid": author_id,
                "name": author_name,
                "lastActionAt": ts,
                "action": "スレッド作成",
            }
        save_local_json()
        ip_last_post_time[client_ip] = time.time()

    trigger_async_hf_sync(DATA_FILE, f"Create thread: {tid}")
    return {"ok": True, "thread": new_thread, "updatedAt": board_db["updatedAt"]}


@app.delete("/api/bbs/threads/{thread_id}")
def bbs_delete_thread(
    thread_id: str,
    userId: Optional[str] = None,
    authorization: Optional[str] = Header(None),
):
    uid = (userId or "").strip()
    is_admin = is_valid_admin_token(authorization) or is_uid_staff_server(uid)

    with data_lock:
        target = next((t for t in board_db["threads"] if str(t.get("id")) == thread_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="指定されたスレッドが見つかりません")
        if not is_admin and str(target.get("authorId", "")) != uid:
            raise HTTPException(status_code=403, detail="削除権限がありません（作成者または管理者のみ）")

        board_db["threads"] = [t for t in board_db["threads"] if str(t.get("id")) != thread_id]
        board_db["posts"] = [p for p in board_db["posts"] if str(p.get("threadId")) != thread_id]
        save_local_json()

    trigger_async_hf_sync(DATA_FILE, f"Delete thread: {thread_id}")
    return {"ok": True, "updatedAt": board_db["updatedAt"]}


@app.post("/api/bbs/posts")
def bbs_create_post(
    req: BbsCreatePostReq,
    request: Request,
    authorization: Optional[str] = Header(None),
):
    tid = req.threadId.strip()
    msg = (req.message or "").strip()
    if not tid or not msg:
        raise HTTPException(status_code=400, detail="スレッドIDとメッセージを入力してください")
    if len(msg) > 1_200_000:
        raise HTTPException(status_code=400, detail="メッセージまたは添付データが大きすぎます")

    is_bot_or_sys = bool(req.asBot or req.asSystem)
    is_admin = is_valid_admin_token(authorization) or is_uid_staff_server(req.authorId or "")
    client_ip = get_client_ip(request)
    if not is_bot_or_sys:
        validate_post_content(msg, client_ip, is_admin=is_admin)

    ts = int(req.createdAt or now_ms())
    pid = (req.id or "").strip() or (f"bot_{ts}_{uuid.uuid4().hex[:5]}" if is_bot_or_sys else f"p_{ts}_{uuid.uuid4().hex[:5]}")
    author_name = (req.author or req.name or "名無しプロゼ民").strip()[:40]
    author_id = "system_notice" if req.asSystem else ("system_bot" if req.asBot else (req.authorId or "").strip()[:64])

    new_post = {
        "id": pid,
        "threadId": tid,
        "name": author_name,
        "author": author_name,
        "authorId": author_id,
        "message": msg,
        "content": msg,
        "createdAt": ts,
    }

    with data_lock:
        target_thread = next((t for t in board_db["threads"] if str(t.get("id")) == tid), None)
        if not target_thread:
            raise HTTPException(status_code=404, detail="指定されたスレッドが見つかりません")

        board_db["posts"].append(new_post)
        target_thread["updatedAt"] = ts
        if author_id and not is_bot_or_sys:
            if req.avatar:
                board_db["avatars"][author_id] = req.avatar
            board_db["activeUsers"][author_id] = {
                "uid": author_id,
                "name": author_name,
                "lastActionAt": ts,
                "action": "レス投稿",
            }
        save_local_json()
        if not is_bot_or_sys:
            ip_last_post_time[client_ip] = time.time()

    trigger_async_hf_sync(DATA_FILE, f"Add post to {tid}")
    return {"ok": True, "post": new_post, "updatedAt": board_db["updatedAt"]}


@app.delete("/api/bbs/posts/{post_id}")
def bbs_delete_post(
    post_id: str,
    userId: Optional[str] = None,
    authorization: Optional[str] = Header(None),
):
    uid = (userId or "").strip()
    is_admin = is_valid_admin_token(authorization) or is_uid_staff_server(uid)

    with data_lock:
        target = next((p for p in board_db["posts"] if str(p.get("id")) == post_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="指定されたレスが見つかりません")
        if not is_admin and str(target.get("authorId", "")) != uid:
            raise HTTPException(status_code=403, detail="削除権限がありません（投稿者または管理者のみ）")

        board_db["posts"] = [p for p in board_db["posts"] if str(p.get("id")) != post_id]
        save_local_json()

    trigger_async_hf_sync(DATA_FILE, f"Delete post: {post_id}")
    return {"ok": True, "updatedAt": board_db["updatedAt"]}


@app.post("/api/bbs/poll/vote")
def bbs_poll_vote(req: BbsPollVoteReq):
    with data_lock:
        target = next(
            (p for p in board_db["posts"] if str(p.get("id")) == req.postId and str(p.get("threadId")) == req.threadId),
            None,
        )
        if not target:
            raise HTTPException(status_code=404, detail="対象のアンケート投稿が見つかりません")

        orig_msg = str(target.get("message") or target.get("content") or "")
        match = re.search(r"\[POLL:(\{[\s\S]*?\})\]", orig_msg)
        if not match:
            raise HTTPException(status_code=400, detail="アンケートデータが見つかりません")

        try:
            poll_obj = json.loads(match.group(1))
        except Exception:
            raise HTTPException(status_code=400, detail="アンケートJSONが破損しています")

        votes = poll_obj.setdefault("votes", {})
        oi_key = str(req.optionIndex)
        cur_list = votes.get(oi_key, [])
        if not isinstance(cur_list, list):
            cur_list = []

        if req.userId in cur_list:
            cur_list = [u for u in cur_list if u != req.userId]
        else:
            cur_list.append(req.userId)
        votes[oi_key] = cur_list

        new_msg = re.sub(
            r"\[POLL:(\{[\s\S]*?\})\]",
            f"[POLL:{json.dumps(poll_obj, ensure_ascii=False)}]",
            orig_msg,
            count=1,
        )
        target["message"] = new_msg
        target["content"] = new_msg

        board_db["activeUsers"][req.userId] = {
            "uid": req.userId,
            "name": (req.name or "名無しプロゼ民")[:40],
            "lastActionAt": now_ms(),
            "action": "アンケート投票",
        }
        save_local_json()

    trigger_async_hf_sync(DATA_FILE, "Vote poll")
    return {"ok": True, "post": target, "updatedAt": board_db["updatedAt"]}


@app.post("/api/bbs/dm")
async def bbs_send_dm(request: Request):
    body = await request.json()
    from_uid = str(body.get("from") or body.get("fromUserId") or "").strip()[:64]
    from_name = str(body.get("fromName") or "名無しプロゼ民").strip()[:40]
    to_uid = str(body.get("to") or body.get("toUserId") or "").strip()[:64]
    to_name = str(body.get("toName") or to_uid).strip()[:40]
    text = str(body.get("text") or body.get("message") or "").strip()

    if not from_uid or not to_uid or not text:
        raise HTTPException(status_code=400, detail="送信元・宛先・メッセージを入力してください")

    client_ip = get_client_ip(request)
    validate_post_content(text, client_ip, is_admin=is_uid_staff_server(from_uid))

    ts = now_ms()
    dm_item = {
        "id": f"dm_{ts}_{uuid.uuid4().hex[:5]}",
        "from": from_uid,
        "fromName": from_name,
        "to": to_uid,
        "toName": to_name,
        "text": text[:1000],
        "createdAt": ts,
    }

    with data_lock:
        board_db["dms"].append(dm_item)
        if len(board_db["dms"]) > 1000:
            board_db["dms"] = board_db["dms"][-1000:]
        board_db["activeUsers"][from_uid] = {
            "uid": from_uid,
            "name": from_name,
            "lastActionAt": ts,
            "action": "DM送信",
        }
        save_local_json()
        ip_last_post_time[client_ip] = time.time()

    trigger_async_hf_sync(DATA_FILE, "Send DM")
    return {"ok": True, "dm": dm_item, "updatedAt": board_db["updatedAt"]}


@app.post("/api/bbs/presence")
def bbs_update_presence(req: BbsPresenceReq):
    uid = req.uid.strip()[:64]
    if not uid:
        raise HTTPException(status_code=400, detail="uid が必要です")
    ts = now_ms()
    with data_lock:
        active = board_db.setdefault("activeUsers", {})
        prune_cutoff = ts - 24 * 60 * 60 * 1000
        for k in list(active.keys()):
            v = active.get(k)
            t_val = v.get("lastActionAt", 0) if isinstance(v, dict) else 0
            if t_val and t_val < prune_cutoff:
                active.pop(k, None)

        active[uid] = {
            "uid": uid,
            "name": (req.name or "名無しプロゼ民").strip()[:40],
            "lastActionAt": ts,
            "action": (req.action or "オンライン在室").strip()[:40],
        }
        if req.avatar:
            board_db["avatars"][uid] = req.avatar
        save_local_json()

    trigger_async_hf_sync(DATA_FILE, "Update presence")
    return {"ok": True, "activeUsers": board_db["activeUsers"], "updatedAt": board_db["updatedAt"]}


@app.post("/api/bbs/avatar")
def bbs_update_avatar(req: BbsAvatarReq):
    uid = req.uid.strip()[:64]
    if not uid or not req.avatar:
        raise HTTPException(status_code=400, detail="uid と avatar が必要です")
    if len(req.avatar) > 200_000:
        raise HTTPException(status_code=400, detail="アイコンデータが大きすぎます")
    with data_lock:
        board_db.setdefault("avatars", {})[uid] = req.avatar
        board_db.setdefault("activeUsers", {})[uid] = {
            "uid": uid,
            "name": (req.name or "名無しプロゼ民").strip()[:40],
            "lastActionAt": now_ms(),
            "action": "プロフィール更新",
        }
        save_local_json()
    trigger_async_hf_sync(DATA_FILE, "Update avatar")
    return {"ok": True, "updatedAt": board_db["updatedAt"]}


# ====================================================
# Ver.6.5 ゲームデータ API (/api/game/* -> game_data.json)
# ====================================================
@app.get("/api/game/meta")
def get_game_meta():
    with game_lock:
        return {
            "ok": True,
            "hfConfigured": sync_state["hfConfigured"],
            "repo": HF_DATASET_REPO,
            "file": GAME_DATA_FILE,
            "oid": compute_content_oid(game_db),
            "updatedAt": game_db.get("updatedAt", 0) if isinstance(game_db, dict) else 0,
        }


@app.get("/api/game/data")
def get_game_data():
    with game_lock:
        return {
            "ok": True,
            "hfConfigured": sync_state["hfConfigured"],
            "data": game_db,
            "updatedAt": game_db.get("updatedAt", 0) if isinstance(game_db, dict) else 0,
            "oid": compute_content_oid(game_db),
        }


@app.post("/api/game/score")
def save_game_score(req: GameScoreSaveReq):
    game_key = req.game.strip()[:30]
    uid = req.uid.strip()[:64]
    name = (req.name or "名無しプロゼ民").strip()[:40]
    if not game_key or not uid:
        raise HTTPException(status_code=400, detail="game と uid が必要です")

    ts = now_ms()
    entry = {
        "game": game_key,
        "uid": uid,
        "name": name,
        "score": req.score,
        "detail": (req.detail or "").strip()[:120],
        "createdAt": ts,
    }
    lower_better = GAME_META_LOWER_BETTER.get(game_key, False)

    with game_lock:
        global game_db
        if isinstance(game_db, list):
            game_db.append(entry)
            game_db = game_db[-500:]
        else:
            if not isinstance(game_db, dict):
                game_db = default_game_db_structure()
            scores_map = game_db.setdefault("scores", {})
            arr = scores_map.get(game_key, [])
            if not isinstance(arr, list):
                arr = []
            arr.append(entry)
            arr.sort(key=lambda x: float(x.get("score", 0)), reverse=not lower_better)
            scores_map[game_key] = arr[:100]
            game_db["updatedAt"] = ts
        save_local_game_json()

    trigger_async_hf_sync(GAME_DATA_FILE, f"Save game score: {game_key}")
    return {"ok": True, "entry": entry, "data": game_db, "updatedAt": ts}


# ====================================================
# ルート直下 静的ファイル配信
# ※ /{filename} のワイルドカードを使うと Gradio の /config 等が 404 になるため個別登録にする
# ====================================================
STATIC_FILES_WHITELIST = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "terms.html": "text/html; charset=utf-8",
    "manifest.json": "application/manifest+json; charset=utf-8",
    "sw.js": "application/javascript; charset=utf-8",
}


def _make_static_handler(filename: str, media_type: str):
    def _handler():
        if os.path.exists(filename):
            return FileResponse(filename, media_type=media_type)
        raise HTTPException(status_code=404, detail="File not found")
    return _handler


for _static_name, _media_type in STATIC_FILES_WHITELIST.items():
    app.add_api_route(
        f"/{_static_name}",
        _make_static_handler(_static_name, _media_type),
        methods=["GET"],
    )


@app.get("/")
def root_status():
    """ルート(/)アクセス時に index.html または稼働ステータスHTMLを返す（ヘルスチェック200保証）。"""
    try:
        if os.path.exists("index.html"):
            return FileResponse("index.html", media_type="text/html; charset=utf-8")
    except Exception as exc:
        print(f"[Root] Failed to serve index.html: {exc!r}", flush=True)
    return HTMLResponse(
        content=(
            "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
            "<title>Prozemi BBS Backend</title></head>"
            "<body style='font-family:sans-serif;padding:24px;line-height:1.7;'>"
            "<h1>✅ Prozemi BBS Backend Running</h1>"
            "<p>ZeroGPU / FastAPI バックエンドは正常に稼働しています。</p>"
            "<ul>"
            "<li><a href='/api/health'>/api/health（疎通確認JSON）</a></li>"
            "<li><a href='/config'>/config（Gradio設定JSON）</a></li>"
            "</ul></body></html>"
        ),
        status_code=200,
    )


# ====================================================
# ZeroGPU 起動チェック突破 ＋ Gradio マウント（/）
# ・FastAPI の /api/* ルートを先に登録しているため、API を生かしたまま
#   Hugging Face 側が期待するルート直下の /config 等を Gradio で応答できる
# ・Uvicorn を直接起動する場合は Blocks.launch() のフックが走らないため、
#   spaces.zero.startup() を明示的に呼び出して @spaces.GPU 関数を登録する
# ====================================================
with gr.Blocks(title="Prozemi BBS ZeroGPU Worker") as _zero_gpu_demo:
    gr.Markdown("Prozemi BBS ZeroGPU Worker Ready")
    _dummy_btn = gr.Button("Ping GPU")
    _dummy_out = gr.Textbox(visible=False)
    _dummy_btn.click(fn=dummy_gpu_warmup, outputs=_dummy_out)

app = gr.mount_gradio_app(app, _zero_gpu_demo, path="/", ssr_mode=False)

if __name__ == "__main__":
    import uvicorn

    # HF Spaces (Gradio SDK) の標準プロキシ先ポートは 7860
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or 7860)

    # ZeroGPU の起動時チェック（No @spaces.GPU function detected during startup）を突破する
    try:
        from spaces import zero as _spaces_zero
        if hasattr(_spaces_zero, "startup"):
            _spaces_zero.startup()
            print("[Startup] ZeroGPU startup report sent via spaces.zero.startup().", flush=True)
        else:
            print("[Startup] spaces.zero.startup() not available; continuing without explicit report.", flush=True)
    except Exception as _zero_err:
        print(f"[Startup] ZeroGPU startup report skipped/failed: {_zero_err!r}", flush=True)

    print(f"[Startup] Starting Uvicorn (FastAPI + Gradio at /, SSR disabled) on 0.0.0.0:{port} ...", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
