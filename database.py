"""
RailPredict AI — SQLite storage for user accounts, login history and booked tickets.

Tables
  users             one row per account (password stored as a salted hash)
  login_history     every login attempt, successful or not
  tickets           every booking, linked to the user who made it
  ticket_passengers passengers on each ticket
  backup_codes      one-time 2FA recovery codes (stored as SHA-256 hashes)
"""

import os
import json
import sqlite3
import hashlib
import datetime
from contextlib import contextmanager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "railpredict.db")
LEGACY_USERS_JSON = os.path.join(BASE_DIR, "data", "users.json")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    username       TEXT    NOT NULL UNIQUE,
    full_name      TEXT    NOT NULL,
    password_hash  TEXT    NOT NULL,
    created_at     TEXT    NOT NULL,
    last_login_at  TEXT
);

CREATE TABLE IF NOT EXISTS login_history (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id             INTEGER REFERENCES users(id) ON DELETE SET NULL,
    username_attempted  TEXT    NOT NULL,
    success             INTEGER NOT NULL,
    ip_address          TEXT,
    user_agent          TEXT,
    attempted_at        TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    pnr              TEXT    NOT NULL UNIQUE,
    user_id          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    train_number     TEXT    NOT NULL,
    train_name       TEXT    NOT NULL,
    coach_class      TEXT    NOT NULL,
    quota            TEXT    NOT NULL,
    corridor         TEXT    NOT NULL,
    from_station     TEXT    NOT NULL,
    to_station       TEXT    NOT NULL,
    travel_date      TEXT    NOT NULL,
    availability     TEXT    NOT NULL,
    base_fare        REAL    NOT NULL,
    convenience_fee  REAL    NOT NULL,
    gst              REAL    NOT NULL,
    grand_total      REAL    NOT NULL,
    trip_shield      INTEGER NOT NULL DEFAULT 1,
    status           TEXT    NOT NULL DEFAULT 'BOOKED' CHECK (status IN ('BOOKED', 'CANCELLED')),
    qr_code_token    TEXT,
    booked_at        TEXT    NOT NULL,
    cancelled_at     TEXT
);

CREATE TABLE IF NOT EXISTS ticket_passengers (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id       INTEGER NOT NULL REFERENCES tickets(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    name            TEXT    NOT NULL,
    age             INTEGER,
    gender          TEXT,
    berth_pref      TEXT,
    berth_type      TEXT,
    booking_status  TEXT    NOT NULL,
    current_status  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS backup_codes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    code_hash  TEXT    NOT NULL,
    created_at TEXT    NOT NULL,
    used_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_backup_codes_user ON backup_codes(user_id);
CREATE INDEX IF NOT EXISTS idx_tickets_user        ON tickets(user_id, booked_at);
CREATE INDEX IF NOT EXISTS idx_login_history_user  ON login_history(user_id, attempted_at);
CREATE INDEX IF NOT EXISTS idx_passengers_ticket   ON ticket_passengers(ticket_id);
"""


# Columns added after the first release; init_db adds them to older database files
MIGRATION_COLUMNS = {
    "users": [
        ("totp_secret", "TEXT"),
        ("totp_enabled", "INTEGER NOT NULL DEFAULT 0"),
        ("totp_last_step", "INTEGER"),
        ("totp_enabled_at", "TEXT"),
    ],
    "login_history": [
        ("method", "TEXT"),
    ],
}


def db_path():
    # RAILPREDICT_DB lets tests (or deployments) point at a different file
    return os.environ.get("RAILPREDICT_DB", DEFAULT_DB_PATH)


def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(demo_username=None, demo_full_name=None, demo_password_hash=None):
    """Create tables, move accounts over from the old users.json, and make sure the demo account exists."""
    with connect() as conn:
        conn.executescript(SCHEMA)
        for table, columns in MIGRATION_COLUMNS.items():
            existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            for name, decl in columns:
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

        if os.path.exists(LEGACY_USERS_JSON) and db_path() == DEFAULT_DB_PATH:
            try:
                with open(LEGACY_USERS_JSON, "r", encoding="utf-8") as f:
                    legacy = json.load(f)
                for username, info in legacy.items():
                    conn.execute(
                        "INSERT OR IGNORE INTO users (username, full_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                        (username, info["full_name"], info["password_hash"], now_iso()),
                    )
                os.replace(LEGACY_USERS_JSON, LEGACY_USERS_JSON + ".migrated")
            except (OSError, ValueError, KeyError):
                pass  # leave the old file alone if it cannot be read

        if demo_username:
            conn.execute(
                "INSERT OR IGNORE INTO users (username, full_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (demo_username, demo_full_name, demo_password_hash, now_iso()),
            )


# ---------------------------------------------------------------------------
# Users & login history
# ---------------------------------------------------------------------------

def get_user_by_username(username):
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id):
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def create_user(username, full_name, password_hash):
    """Returns the new user's id, or None if the username is taken."""
    try:
        with connect() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, full_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, full_name, password_hash, now_iso()),
            )
            return cur.lastrowid
    except sqlite3.IntegrityError:
        return None


def record_login(username_attempted, user_id, success, ip_address=None, user_agent=None, method="password"):
    """Log one login attempt; on success also stamp users.last_login_at.
    Returns the previous last_login_at (so the UI can show 'last login')."""
    ts = now_iso()
    previous = None
    with connect() as conn:
        if success and user_id is not None:
            row = conn.execute("SELECT last_login_at FROM users WHERE id = ?", (user_id,)).fetchone()
            previous = row["last_login_at"] if row else None
            conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (ts, user_id))
        conn.execute(
            "INSERT INTO login_history (user_id, username_attempted, success, ip_address, user_agent, attempted_at, method) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, username_attempted, 1 if success else 0, ip_address, (user_agent or "")[:300], ts, method),
        )
    return previous


def get_login_history(user_id, limit=10):
    with connect() as conn:
        rows = conn.execute(
            "SELECT success, ip_address, user_agent, attempted_at, method FROM login_history "
            "WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Two-factor authentication
# ---------------------------------------------------------------------------

def hash_backup_code(code):
    normalized = code.replace("-", "").replace(" ", "").upper()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def enable_totp(user_id, secret, backup_codes):
    """Turn 2FA on with a confirmed secret and replace the user's backup codes."""
    ts = now_iso()
    with connect() as conn:
        conn.execute(
            "UPDATE users SET totp_secret = ?, totp_enabled = 1, totp_last_step = NULL, totp_enabled_at = ? WHERE id = ?",
            (secret, ts, user_id),
        )
        conn.execute("DELETE FROM backup_codes WHERE user_id = ?", (user_id,))
        conn.executemany(
            "INSERT INTO backup_codes (user_id, code_hash, created_at) VALUES (?, ?, ?)",
            [(user_id, hash_backup_code(c), ts) for c in backup_codes],
        )


def replace_backup_codes(user_id, backup_codes):
    ts = now_iso()
    with connect() as conn:
        conn.execute("DELETE FROM backup_codes WHERE user_id = ?", (user_id,))
        conn.executemany(
            "INSERT INTO backup_codes (user_id, code_hash, created_at) VALUES (?, ?, ?)",
            [(user_id, hash_backup_code(c), ts) for c in backup_codes],
        )


def disable_totp(user_id):
    with connect() as conn:
        conn.execute(
            "UPDATE users SET totp_secret = NULL, totp_enabled = 0, totp_last_step = NULL, totp_enabled_at = NULL WHERE id = ?",
            (user_id,),
        )
        conn.execute("DELETE FROM backup_codes WHERE user_id = ?", (user_id,))


def claim_totp_step(user_id, step):
    """Mark a TOTP time step as used. Returns False if that step (or a later one) was already used,
    so the same code cannot be replayed."""
    with connect() as conn:
        cur = conn.execute(
            "UPDATE users SET totp_last_step = ? WHERE id = ? AND (totp_last_step IS NULL OR totp_last_step < ?)",
            (step, user_id, step),
        )
        return cur.rowcount == 1


def use_backup_code(user_id, code):
    """Consume one unused backup code. Returns True if it was valid."""
    with connect() as conn:
        cur = conn.execute(
            "UPDATE backup_codes SET used_at = ? WHERE id = ("
            "  SELECT id FROM backup_codes WHERE user_id = ? AND code_hash = ? AND used_at IS NULL LIMIT 1)",
            (now_iso(), user_id, hash_backup_code(code)),
        )
        return cur.rowcount == 1


def count_unused_backup_codes(user_id):
    with connect() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM backup_codes WHERE user_id = ? AND used_at IS NULL", (user_id,)
        ).fetchone()[0]


def count_recent_failed_2fa(user_id, minutes):
    since = (datetime.datetime.now() - datetime.timedelta(minutes=minutes)).isoformat(timespec="seconds")
    with connect() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM login_history WHERE user_id = ? AND success = 0 AND method = '2fa' AND attempted_at >= ?",
            (user_id, since),
        ).fetchone()[0]


# ---------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------

def pnr_exists(pnr):
    with connect() as conn:
        return conn.execute("SELECT 1 FROM tickets WHERE pnr = ?", (pnr,)).fetchone() is not None


def save_ticket(user_id, ticket):
    """Insert a ticket and its passengers in one transaction. Returns the ticket id."""
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO tickets (pnr, user_id, train_number, train_name, coach_class, quota, corridor,
                                    from_station, to_station, travel_date, availability, base_fare,
                                    convenience_fee, gst, grand_total, trip_shield, status, qr_code_token, booked_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'BOOKED', ?, ?)""",
            (ticket["pnr"], user_id, ticket["train_number"], ticket["train_name"], ticket["coach_class"],
             ticket["quota"], ticket["corridor"], ticket["from_station"], ticket["to_station"],
             ticket["travel_date"], ticket["availability"], ticket["total_fare"], ticket["convenience_fee"],
             ticket["gst"], ticket["grand_total"], 1 if ticket.get("trip_shield", True) else 0,
             ticket.get("qr_code_token"), now_iso()),
        )
        ticket_id = cur.lastrowid
        for i, p in enumerate(ticket["passengers"], start=1):
            conn.execute(
                """INSERT INTO ticket_passengers (ticket_id, seq, name, age, gender, berth_pref, berth_type,
                                                  booking_status, current_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ticket_id, i, p["name"], p.get("age"), p.get("gender"), p.get("berth_pref"),
                 p.get("berth_type"), p["booking_status"], p["current_status"]),
            )
        return ticket_id


def _ticket_row_to_dict(conn, row):
    t = dict(row)
    passengers = conn.execute(
        "SELECT name, age, gender, berth_pref, berth_type, booking_status, current_status "
        "FROM ticket_passengers WHERE ticket_id = ? ORDER BY seq",
        (t["id"],),
    ).fetchall()
    t["passengers"] = [dict(p) for p in passengers]
    t["total_fare"] = t.pop("base_fare")
    t["trip_shield"] = bool(t["trip_shield"])
    booked = datetime.datetime.fromisoformat(t["booked_at"])
    t["booking_timestamp"] = booked.strftime("%d-%b-%Y %H:%M:%S IST")
    try:
        travel = datetime.date.fromisoformat(t["travel_date"])
        t["is_upcoming"] = travel >= datetime.date.today()
    except ValueError:
        t["is_upcoming"] = True
    del t["user_id"]
    return t


def get_tickets_for_user(user_id):
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM tickets WHERE user_id = ? ORDER BY booked_at DESC, id DESC", (user_id,)
        ).fetchall()
        return [_ticket_row_to_dict(conn, r) for r in rows]


def get_ticket(user_id, pnr):
    with connect() as conn:
        row = conn.execute("SELECT * FROM tickets WHERE user_id = ? AND pnr = ?", (user_id, pnr)).fetchone()
        return _ticket_row_to_dict(conn, row) if row else None


def cancel_ticket(user_id, pnr):
    """Cancel one of the user's own tickets. Returns 'ok', 'not_found' or 'already_cancelled'."""
    with connect() as conn:
        row = conn.execute("SELECT status FROM tickets WHERE user_id = ? AND pnr = ?", (user_id, pnr)).fetchone()
        if not row:
            return "not_found"
        if row["status"] == "CANCELLED":
            return "already_cancelled"
        conn.execute(
            "UPDATE tickets SET status = 'CANCELLED', cancelled_at = ? WHERE user_id = ? AND pnr = ?",
            (now_iso(), user_id, pnr),
        )
        conn.execute(
            "UPDATE ticket_passengers SET current_status = 'CANCELLED' "
            "WHERE ticket_id = (SELECT id FROM tickets WHERE user_id = ? AND pnr = ?)",
            (user_id, pnr),
        )
        return "ok"


def get_booking_stats(user_id):
    today = datetime.date.today().isoformat()
    with connect() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS total,
                      SUM(CASE WHEN status = 'BOOKED' AND travel_date >= ? THEN 1 ELSE 0 END) AS upcoming,
                      SUM(CASE WHEN status = 'BOOKED' AND travel_date <  ? THEN 1 ELSE 0 END) AS completed,
                      SUM(CASE WHEN status = 'CANCELLED' THEN 1 ELSE 0 END) AS cancelled,
                      COALESCE(SUM(CASE WHEN status = 'BOOKED' THEN grand_total ELSE 0 END), 0) AS total_spent
               FROM tickets WHERE user_id = ?""",
            (today, today, user_id),
        ).fetchone()
        return {k: (row[k] or 0) for k in row.keys()}
