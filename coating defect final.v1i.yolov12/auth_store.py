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
ROLES = ('admin', 'inspector')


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
            self._migrate(db)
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
                db.execute('INSERT INTO users(username,salt,password_hash,role) VALUES(?,?,?,?)',
                           ('admin', salt, password_hash(password, salt), 'admin'))
        os.chmod(self.db, 0o600)

    @staticmethod
    def _migrate(db):
        """Add role and indexed inspection columns to databases created by older versions."""
        user_columns = {row[1] for row in db.execute('PRAGMA table_info(users)')}
        if 'role' not in user_columns:
            db.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'inspector'")
            db.execute("UPDATE users SET role='admin' WHERE username='admin'")
        columns = {row[1] for row in db.execute('PRAGMA table_info(inspections)')}
        added = False
        for name in ('hold_id', 'face', 'created_at'):
            if name not in columns:
                db.execute(f'ALTER TABLE inspections ADD COLUMN {name} TEXT')
                added = True
        if added:
            for identifier, record in db.execute('SELECT id, record FROM inspections').fetchall():
                data = json.loads(record)
                db.execute('UPDATE inspections SET hold_id=?, face=?, created_at=? WHERE id=?',
                           (data.get('hold_id'), data.get('face'), data.get('created_at'), identifier))
        db.execute('CREATE INDEX IF NOT EXISTS inspections_owner_hold ON inspections(username, hold_id)')
        db.commit()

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

    def role(self, username):
        with self.connect() as db:
            row = db.execute('SELECT role FROM users WHERE username=?', (username,)).fetchone()
            return row[0] if row else ''

    def add_user(self, username, role='inspector'):
        """Create a user with a random password stored in a private 0600 file (never printed)."""
        if role not in ROLES:
            raise ValueError('role must be one of ' + ', '.join(ROLES))
        if not username or len(username) > 100 or not all(c.isalnum() or c in '._-' for c in username):
            raise ValueError('username: 1-100 letters, digits, dot, dash or underscore')
        password = secrets.token_urlsafe(18)
        salt = secrets.token_hex(16)
        with self.connect() as db:
            db.execute('INSERT INTO users(username,salt,password_hash,role) VALUES(?,?,?,?)',
                       (username, salt, password_hash(password, salt), role))
        credential = self.directory / f'LOGIN_{username}.txt'
        with open(credential, 'w', opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
            out.write(f'username: {username}\npassword: {password}\nrole: {role}\n')
        return credential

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
        # The bootstrap password is no longer valid; remove its plain-text copy.
        for name in ('ADMIN_LOGIN.txt', f'LOGIN_{username}.txt'):
            path = self.directory / name
            if path.exists() and (name != 'ADMIN_LOGIN.txt' or username == 'admin'):
                path.unlink()
        return token

    def save(self, username, record, image):
        with self.connect() as db:
            db.execute('INSERT INTO inspections(id,username,record,image,hold_id,face,created_at) VALUES(?,?,?,?,?,?,?)',
                       (record['id'], username, json.dumps(record, ensure_ascii=False), image,
                        record.get('hold_id'), record.get('face'), record.get('created_at')))

    def history(self, username):
        with self.connect() as db:
            rows = db.execute('SELECT record FROM inspections WHERE username=? ORDER BY rowid DESC', (username,)).fetchall()
        return [{k: v for k, v in json.loads(row[0]).items() if k != 'detections'} for row in rows]

    def get(self, username, identifier):
        with self.connect() as db:
            row = db.execute('SELECT record,image FROM inspections WHERE id=? AND username=?', (identifier, username)).fetchone()
        return (json.loads(row[0]), row[1]) if row else None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Quản lý tài khoản')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--init-admin', action='store_true', help='Tạo tài khoản admin lần đầu')
    group.add_argument('--add-user', metavar='USERNAME', help='Tạo tài khoản mới')
    parser.add_argument('--role', choices=ROLES, default='inspector')
    args = parser.parse_args()
    store = AuthStore()
    if args.add_user:
        path = store.add_user(args.add_user, args.role)
        print(f'Created {args.role} {args.add_user}; password stored privately in {path.relative_to(path.parent.parent)} (not printed).')
    else:
        print('Admin credentials stored privately in .cargo_private/ADMIN_LOGIN.txt (not printed). '
              'The file is deleted after the first password change.')
