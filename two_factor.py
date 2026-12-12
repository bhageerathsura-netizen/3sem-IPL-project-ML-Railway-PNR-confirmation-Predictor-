"""
RailPredict AI — two-factor authentication with an authenticator app (TOTP, RFC 6238).

Works with Google Authenticator, Microsoft Authenticator, Authy and similar apps:
the app and the server share a secret, and both turn the current 30-second
time window into the same 6-digit code.
"""

import io
import time
import secrets

import pyotp
import qrcode
import qrcode.image.svg

ISSUER_NAME = "RailPredict AI"
BACKUP_CODE_COUNT = 8
# Accept the previous and next 30-second window too, so a slightly slow phone clock still works
VALID_WINDOW = 1
# Wrong 2FA codes allowed per account before it is locked for LOCKOUT_MINUTES
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_MINUTES = 10


def new_secret():
    return pyotp.random_base32()


def provisioning_uri(secret, username):
    return pyotp.TOTP(secret).provisioning_uri(name=username, issuer_name=ISSUER_NAME)


def qr_svg(data):
    """QR code as an inline SVG string (no image library needed)."""
    img = qrcode.make(data, image_factory=qrcode.image.svg.SvgPathImage, box_size=8, border=2)
    buf = io.BytesIO()
    img.save(buf)
    svg = buf.getvalue().decode("utf-8")
    # Drop the XML declaration so it can sit inside HTML
    return svg[svg.index("<svg"):]


def format_secret(secret):
    """ABCD EFGH IJKL ... for typing into an app by hand."""
    return " ".join(secret[i:i + 4] for i in range(0, len(secret), 4))


def normalize_code(code):
    return (code or "").replace(" ", "").replace("-", "").strip()


def matching_step(secret, code, now=None):
    """Return the 30-second time step the code belongs to, or None if it is wrong.
    The step number is stored after a successful login so the same code can't be used twice."""
    code = normalize_code(code)
    if not (code.isdigit() and len(code) == 6):
        return None
    totp = pyotp.TOTP(secret)
    now = time.time() if now is None else now
    current = int(now // totp.interval)
    for offset in range(-VALID_WINDOW, VALID_WINDOW + 1):
        step = current + offset
        if secrets.compare_digest(totp.at(step * totp.interval), code):
            return step
    return None


def new_backup_codes(count=BACKUP_CODE_COUNT):
    """Codes like 'K7QF-M2XA': 8 characters from an alphabet without look-alikes (0/O, 1/I)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    codes = []
    for _ in range(count):
        raw = "".join(secrets.choice(alphabet) for _ in range(8))
        codes.append(f"{raw[:4]}-{raw[4:]}")
    return codes


def looks_like_backup_code(code):
    # App codes are 6 digits; backup codes are 8 characters
    return len(normalize_code(code)) == 8
