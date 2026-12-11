"""Private SQLite authentication and inspection storage (stdlib only)."""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time

DEFAULT_DIR = Path(__file__).resolve().parent / '.cargo_private'
SESSION_SECONDS = 12 * 60 * 60


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 310000).hex()


class AuthStore:
    def __init__(self, directory=DEFAULT_DIR):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.directory, 0o700)
        self.db = self.directory / 'cargo.sqlite3'
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY, salt TEXT NOT NULL, password_hash TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, username TEXT NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS inspections(id TEXT PRIMARY KEY, username TEXT NOT NULL, record TEXT NOT NULL, image BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS login_attempts(ip TEXT NOT NULL, created REAL NOT NULL);
            ''')
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM users LIMIT 1').fetchone():
                credential = self.directory / 'ADMIN_LOGIN.txt'
                if credential.exists():
                    # Recover a bootstrap interrupted after writing the private file.
                    lines = credential.read_text().splitlines()
                    if len(lines) != 2 or lines[0] != 'username: admin' or not lines[1].startswith('password: ') or len(lines[1]) < 30:
                        raise RuntimeError('Invalid private bootstrap file; manual recovery required')
                    password = lines[1][10:]
                    os.chmod(credential, 0o600)
                else:
                    password = secrets.token_urlsafe(24)
                    with open(credential, 'x', opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
                        out.write('username: admin\npassword: ' + password + '\n')
                        out.flush()
                        os.fsync(out.fileno())
                salt = secrets.token_hex(16)
                db.execute('INSERT INTO users VALUES(?,?,?)', ('admin', salt, password_hash(password, salt)))
        os.chmod(self.db, 0o600)

    def connect(self):
        return sqlite3.connect(self.db, timeout=15)

    def allow_login(self, ip):
        now = time.time()
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM login_attempts WHERE created < ?', (now - 300,))
            count = db.execute('SELECT COUNT(*) FROM login_attempts WHERE ip=?', (ip,)).fetchone()[0]
            if count >= 10:
                return False
            db.execute('INSERT INTO login_attempts VALUES(?,?)', (ip, now))
        return True

    def login(self, username, password):
        with self.connect() as db:
            row = db.execute('SELECT salt,password_hash FROM users WHERE username=?', (username,)).fetchone()
            salt, expected = row or ('00' * 16, '00' * 32)
            valid = hmac.compare_digest(password_hash(password, salt), expected)
            if not row or not valid:
                return None
            token = secrets.token_urlsafe(32)
            db.execute('DELETE FROM sessions WHERE expires <= ?', (time.time(),))
            db.execute('INSERT INTO sessions VALUES(?,?,?)', (self.digest(token), username, time.time() + SESSION_SECONDS))
            return token

    @staticmethod
    def digest(token):
        return hashlib.sha256(token.encode()).hexdigest()

    def session(self, token):
        if not token or len(token) > 256:
            return None
        with self.connect() as db:
            row = db.execute('SELECT username FROM sessions WHERE token_hash=? AND expires>?', (self.digest(token), time.time())).fetchone()
            return row[0] if row else None

    def logout(self, token):
        with self.connect() as db:
            db.execute('DELETE FROM sessions WHERE token_hash=?', (self.digest(token or ''),))

    def change_password(self, username, current_password, new_password):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT salt,password_hash FROM users WHERE username=?', (username,)).fetchone()
            salt, expected = row or ('00' * 16, '00' * 32)
            valid = hmac.compare_digest(password_hash(current_password, salt), expected)
            if not row or not valid:
                return None
            new_salt = secrets.token_hex(16)
            db.execute('UPDATE users SET salt=?, password_hash=? WHERE username=?',
                       (new_salt, password_hash(new_password, new_salt), username))
            db.execute('DELETE FROM sessions WHERE username=?', (username,))
            token = secrets.token_urlsafe(32)
            db.execute('INSERT INTO sessions VALUES(?,?,?)', (self.digest(token), username, time.time() + SESSION_SECONDS))
            return token

    def save(self, username, record, image):
        with self.connect() as db:
            db.execute('INSERT INTO inspections VALUES(?,?,?,?)', (record['id'], username, json.dumps(record, ensure_ascii=False), image))

    def history(self, username):
        with self.connect() as db:
            rows = db.execute('SELECT record FROM inspections WHERE username=? ORDER BY rowid DESC', (username,)).fetchall()
        return [{k: v for k, v in json.loads(row[0]).items() if k != 'detections'} for row in rows]

    def get(self, username, identifier):
        with self.connect() as db:
            row = db.execute('SELECT record,image FROM inspections WHERE id=? AND username=?', (identifier, username)).fetchone()
        return (json.loads(row[0]), row[1]) if row else None


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--init-admin', action='store_true', required=True)
    parser.parse_args()
    AuthStore()
    print('Admin credentials stored privately in .cargo_private/ADMIN_LOGIN.txt (not printed).')
