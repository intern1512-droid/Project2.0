"""Login for VisionTrack with one predefined account. Connect with setup_auth(app).

Set or change the password:  python -m app.web.auth
"""
from __future__ import annotations

import base64, hashlib, hmac, json, os, secrets, time
from getpass import getpass

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from app.config import BASE_DIR, DATABASE_URL  # importing this also loads .env

SECRET = os.getenv("AUTH_SECRET", "")
BASE_URL = os.getenv("APP_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
USERNAME = (os.getenv("LOGIN_USERNAME", "").strip() or "nagriv_admin").lower()
COOKIE = "vt_session"
SESSION_SECONDS = 12 * 3600
_failures: list[float] = []


def _db(sql: str, params=()):
    with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn, conn.cursor() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS app_users (email TEXT PRIMARY KEY, password_hash TEXT NOT NULL)")
        cur.execute("ALTER TABLE app_users ADD COLUMN IF NOT EXISTS username TEXT")
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS app_users_username ON app_users (username)")
        cur.execute(sql, params)
        return cur.fetchone() if cur.description else None


def get_hash(email: str) -> str:
    row = _db("SELECT password_hash FROM app_users WHERE email=%s", (email,))
    return row[0] if row else ""


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${key.hex()}"


def set_password(password: str) -> None:
    """Store only a salted scrypt hash of the password."""
    _db("INSERT INTO app_users (email, password_hash, username) VALUES (%s,%s,%s) "
        "ON CONFLICT (email) DO UPDATE SET password_hash=EXCLUDED.password_hash, username=EXCLUDED.username",
        (USERNAME, hash_password(password), USERNAME))


def sign(data: dict, seconds: int) -> str:
    body = base64.urlsafe_b64encode(json.dumps({**data, "exp": time.time() + seconds}).encode()).decode()
    return body + "." + hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()


def unsign(token: str, kind: str) -> dict | None:
    try:
        body, mac = token.rsplit(".", 1)
        good = hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(mac, good):
            return None
        data = json.loads(base64.urlsafe_b64decode(body))
        return data if data["kind"] == kind and data["exp"] > time.time() else None
    except Exception:
        return None


class Login(BaseModel):
    username: str
    password: str
    confirm: str


def setup_auth(app: FastAPI) -> None:
    if len(SECRET) < 32:
        raise RuntimeError("Set AUTH_SECRET (32+ characters) in .env")

    def signed_in(request: Request) -> bool:
        session = unsign(request.cookies.get(COOKIE, ""), "session")
        return bool(session and session.get("email") == USERNAME)

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        path = request.url.path
        public = path in ("/login", "/auth/login", "/auth/logout", "/static/auth/login-bg.png")
        if not public and not signed_in(request):
            if path == "/":
                return RedirectResponse("/login")
            return JSONResponse({"detail": "Please sign in."}, status_code=401)
        return await call_next(request)

    @app.get("/login")
    def login_page():
        return FileResponse(BASE_DIR / "app" / "static" / "auth" / "login.html",
                            headers={"Cache-Control": "no-store"})

    @app.post("/auth/login")
    def login(data: Login):
        now = time.time()
        _failures[:] = [t for t in _failures if t > now - 300]
        if len(_failures) >= 5:
            raise HTTPException(429, "Too many attempts. Try again in 5 minutes.")
        if data.password != data.confirm:
            raise HTTPException(400, "Passwords do not match.")
        stored = get_hash(USERNAME)
        if data.username.strip().lower() != USERNAME or not stored or not hmac.compare_digest(
                stored, hash_password(data.password, bytes.fromhex(stored.split("$")[0]))):
            _failures.append(now)
            raise HTTPException(401, "Wrong username or password.")
        _failures.clear()
        response = JSONResponse({"ok": True})
        response.set_cookie(COOKIE, sign({"kind": "session", "email": USERNAME}, SESSION_SECONDS),
                            httponly=True, samesite="lax", secure=BASE_URL.startswith("https"))
        return response

    @app.get("/auth/me")
    def me():
        return {"name": USERNAME.replace("_", " ").title()}

    @app.post("/auth/logout")
    def logout():
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE)
        return response


if __name__ == "__main__":
    password = getpass(f"New password for {USERNAME} (6+ characters): ")
    if len(password) < 6 or password != getpass("Confirm password: "):
        raise SystemExit("Password is too short or does not match.")
    set_password(password)
    print("Password hash saved for", USERNAME)