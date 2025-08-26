import re

HEX_RE = r"[0-9a-fA-F]"
PATTERNS = {
    # Hashes "raw" (solo hex)
    "md5": re.compile(rf"^{HEX_RE}{{32}}$"),
    "sha1": re.compile(rf"^{HEX_RE}{{40}}$"),
    "sha224": re.compile(rf"^{HEX_RE}{{56}}$"),
    "sha256": re.compile(rf"^{HEX_RE}{{64}}$"),
    "sha384": re.compile(rf"^{HEX_RE}{{96}}$"),
    "sha512": re.compile(rf"^{HEX_RE}{{128}}$"),
    # Bcrypt ($2a$, $2b$, $2y$) – longitud fija de 60
    "bcrypt": re.compile(r"^\$(2[aby])\$\d{2}\$[./A-Za-z0-9]{53}$"),
    # Unix crypt variantes
    "md5-crypt": re.compile(r"^\$1\$[./A-Za-z0-9]+\$[./A-Za-z0-9]{22}$"),
    "sha256-crypt": re.compile(r"^\$5\$[./A-Za-z0-9]+\$[./A-Za-z0-9]{43}$"),
    "sha512-crypt": re.compile(r"^\$6\$[./A-Za-z0-9]+\$[./A-Za-z0-9]{86}$"),
    # PBKDF2 estilos comunes (Flask/Django/Passlib)
    "pbkdf2-sha256": re.compile(
        r"^pbkdf2:sha256:\d+\$[A-Za-z0-9./]+\$[A-Za-z0-9./+=]+$"
    ),
    "pbkdf2-sha1": re.compile(r"^pbkdf2:sha1:\d+\$[A-Za-z0-9./]+\$[A-Za-z0-9./+=]+$"),
    "pbkdf2-django-sha256": re.compile(
        r"^pbkdf2_sha256\$\d+\$[A-Za-z0-9./]+\$[A-Za-z0-9./+=]+$"
    ),
    # Argon2 (libsodium/Passlib)
    "argon2": re.compile(r"^\$argon2(id|i|d)\$.*$"),
    # scrypt
    "scrypt": re.compile(r"^\$scrypt\$.*$"),
    # Formatos prefijados
    "sha256-prefixed": re.compile(r"^sha256\$[A-Za-z0-9./+=-]+$"),
    "sha1-prefixed": re.compile(r"^sha1\$[A-Za-z0-9./+=-]+$"),
}

PROFILE_A = {
    "@": "a",
    "4": "a",
    "0": "o",
    "1": "l",
    "!": "i",
    "3": "e",
    "5": "s",
    "7": "t",
    "$": "s",
}
PROFILE_B = {
    "@": "a",
    "4": "a",
    "0": "o",
    "1": "i",
    "!": "i",
    "3": "e",
    "5": "s",
    "7": "t",
    "$": "s",
}
