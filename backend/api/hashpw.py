"""Generate a password hash for ADMIN_PASSWORD_HASH:  python -m api.hashpw"""
import getpass

from werkzeug.security import generate_password_hash

if __name__ == "__main__":
    print(generate_password_hash(getpass.getpass("Admin password: ")))
