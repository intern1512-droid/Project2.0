"""Login for VisionTrack. Connect with setup_auth(app).

Create or change a password:  python -m app.web.auth you@gmail.com
"""
from __future__ import annotations

import base64, hashlib, hmac, json, logging, os, re, secrets, smtplib, sys, time
import urllib.parse, urllib.request
from email.message import EmailMessage
from getpass import getpass

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from app.config import BASE_DIR, DATABASE_URL  # importing this also loads .env

log = logging.getLogger(__name__)
SECRET = os.getenv("AUTH_SECRET", "")
BASE_URL = os.getenv("APP_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
GOOGLE_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
COOKIE = "vt_session"
_failures: dict[str, list[float]] = {}


class _Allowed(set):
    def __contains__(self, email):
        return super().__contains__("*") or super().__contains__(email)


ALLOWED = _Allowed(e.strip().lower() for e in os.getenv("ALLOWED_EMAILS", "").split(",") if e.strip())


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


def set_password(email: str, password: str) -> None:
    _db("INSERT INTO app_users (email, password_hash) VALUES (%s,%s) "
        "ON CONFLICT (email) DO UPDATE SET password_hash=EXCLUDED.password_hash",
        (email, hash_password(password)))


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


def _start_session(response, email: str, remember: bool):
    seconds = 30 * 86400 if remember else 12 * 3600
    response.set_cookie(COOKIE, sign({"kind": "session", "email": email}, seconds),
                        max_age=seconds if remember else None, httponly=True,
                        samesite="lax", secure=BASE_URL.startswith("https"))
    return response


class Login(BaseModel):
    email: str  # email or username
    password: str
    remember: bool = False


class Register(BaseModel):
    username: str
    email: str
    password: str


class Forgot(BaseModel):
    email: str


class Reset(BaseModel):
    token: str
    password: str


def setup_auth(app: FastAPI) -> None:
    if len(SECRET) < 32:
        raise RuntimeError("Set AUTH_SECRET (32+ characters) in .env")

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        path = request.url.path
        public = path == "/login" or path.startswith("/auth/") or path == "/static/auth/login-bg.png"
        if not public:
            session = unsign(request.cookies.get(COOKIE, ""), "session")
            if not session or session["email"] not in ALLOWED:
                if path == "/":
                    return RedirectResponse("/login")
                return JSONResponse({"detail": "Please sign in."}, status_code=401)
        return await call_next(request)

    @app.get("/login")
    def login_page():
        return FileResponse(BASE_DIR / "app" / "static" / "auth" / "login.html",
                            headers={"Cache-Control": "no-store"})

    @app.post("/auth/register")
    def register(data: Register):
        name = data.username.strip().lower()
        email = data.email.strip().lower()
        if not re.fullmatch(r"[a-z0-9_.-]{3,30}", name):
            raise HTTPException(400, "Username: 3-30 letters, numbers, dot, dash or underscore.")
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) or email not in ALLOWED:
            raise HTTPException(400, "This email can't be registered.")
        if len(data.password) < 8:
            raise HTTPException(400, "Use a password of at least 8 characters.")
        row = _db("INSERT INTO app_users (email, password_hash, username) VALUES (%s,%s,%s) "
                  "ON CONFLICT DO NOTHING RETURNING email",
                  (email, hash_password(data.password), name))
        if not row:
            raise HTTPException(400, "Username or email already exists.")
        return _start_session(JSONResponse({"ok": True}), email, False)

    @app.post("/auth/login")
    def login(data: Login):
        who = data.email.strip().lower()
        row = _db("SELECT email, password_hash FROM app_users WHERE email=%s OR username=%s", (who, who))
        email, stored = row if row else (who, "")
        recent = [t for t in _failures.get(email, []) if t > time.time() - 300]
        if len(recent) >= 5:
            raise HTTPException(429, "Too many attempts. Try again in 5 minutes.")
        if email not in ALLOWED or not stored or not hmac.compare_digest(
                stored, hash_password(data.password, bytes.fromhex(stored.split("$")[0]))):
            _failures[email] = recent + [time.time()]
            raise HTTPException(401, "Wrong username, email or password.")
        _failures.pop(email, None)
        return _start_session(JSONResponse({"ok": True}), email, data.remember)
    
    @app.get("/auth/me")
    def me(request: Request):
        session = unsign(request.cookies.get(COOKIE, ""), "session")
        if not session:
            raise HTTPException(401, "Please sign in.")
        email = session["email"]
        row = _db("SELECT username FROM app_users WHERE email=%s", (email,))
        name = (row and row[0]) or email.split("@")[0].rstrip("0123456789") or "User"
        return {"name": name.title()}

    @app.post("/auth/logout")
    def logout():
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE)
        return response

    @app.get("/auth/google")
    def google_start(remember: bool = False):
        if not (GOOGLE_ID and GOOGLE_SECRET):
            return RedirectResponse("/login?error=Google+sign-in+is+not+set+up+yet")
        state = sign({"kind": "state", "n": secrets.token_hex(8), "r": remember}, 600)
        query = urllib.parse.urlencode({
            "client_id": GOOGLE_ID, "redirect_uri": f"{BASE_URL}/auth/google/callback",
            "response_type": "code", "scope": "openid email", "state": state,
            "prompt": "select_account"})
        response = RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + query)
        response.set_cookie("vt_state", state, max_age=600, httponly=True, samesite="lax")
        return response

    @app.get("/auth/google/callback")
    def google_callback(request: Request, code: str = "", state: str = ""):
        data = unsign(state, "state")
        if not code or not data or state != request.cookies.get("vt_state"):
            return RedirectResponse("/login?error=Google+sign-in+failed")
        try:
            form = urllib.parse.urlencode({
                "code": code, "client_id": GOOGLE_ID, "client_secret": GOOGLE_SECRET,
                "redirect_uri": f"{BASE_URL}/auth/google/callback",
                "grant_type": "authorization_code"}).encode()
            with urllib.request.urlopen("https://oauth2.googleapis.com/token", form, timeout=10) as r:
                token = json.load(r)["access_token"]
            req = urllib.request.Request("https://openidconnect.googleapis.com/v1/userinfo",
                                         headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=10) as r:
                user = json.load(r)
        except Exception:
            log.exception("Google sign-in failed")
            return RedirectResponse("/login?error=Google+sign-in+failed")
        email = str(user.get("email", "")).lower()
        if not user.get("email_verified") or email not in ALLOWED:
            return RedirectResponse("/login?error=Access+denied+for+this+account")
        return _start_session(RedirectResponse("/"), email, data["r"])

    @app.post("/auth/forgot")
    def forgot(data: Forgot):
        email = data.email.strip().lower()
        if "@" in email and email in ALLOWED:
            token = sign({"kind": "reset", "email": email, "old": get_hash(email)[-16:]}, 1800)
            link = f"{BASE_URL}/login?reset={token}"
            if not os.getenv("SMTP_HOST"):
                print(f"\nPASSWORD RESET LINK for {email}:\n{link}\n")
            else:
                msg = EmailMessage()
                msg["Subject"], msg["To"] = "Reset your VisionTrack password", email
                msg["From"] = f'VisionTrack <{os.getenv("SMTP_USER", "")}>'
                msg.set_content("We received a request to reset your VisionTrack password.\n\n"
                                f"Open this link within 30 minutes:\n{link}\n\n"
                                "If you didn't ask for this, ignore this email.")
                msg.add_alternative(f"""\
<div style="font-family:Arial,sans-serif;font-size:15px;color:#141a2e;line-height:1.5">
  <h2 style="margin:0 0 12px">VisionTrack</h2>
  <p>Hello, we received a request to reset your password.</p>
  <p><a href="{link}" style="display:inline-block;background:#2563eb;color:#ffffff;text-decoration:none;font-weight:bold;padding:12px 22px;border-radius:8px">Reset password</a></p>
  <p style="font-size:13px;color:#59617a">This link expires in 30 minutes. If you didn't ask for this, ignore this email.</p>
</div>""", subtype="html")
                try:
                    with smtplib.SMTP(os.getenv("SMTP_HOST"), int(os.getenv("SMTP_PORT", "587")), timeout=10) as s:
                        s.starttls()
                        s.login(os.getenv("SMTP_USER", ""), os.getenv("SMTP_PASSWORD", ""))
                        s.send_message(msg)
                except Exception:
                    log.exception("Could not send reset email")
        return {"message": "If this email is approved, a reset link has been sent."}

    @app.post("/auth/reset")
    def reset(data: Reset):
        token = unsign(data.token, "reset")
        if not token or token["email"] not in ALLOWED or get_hash(token["email"])[-16:] != token["old"]:
            raise HTTPException(400, "This link is invalid or has expired.")
        if len(data.password) < 8:
            raise HTTPException(400, "Use at least 8 characters.")
        set_password(token["email"], data.password)
        return {"message": "Password saved. You can sign in now."}


if __name__ == "__main__":
    address = sys.argv[1].strip().lower()
    password = getpass("New password (8+ characters): ")
    if len(password) < 8:
        raise SystemExit("Password is too short.")
    set_password(address, password)
    print("Account saved for", address)