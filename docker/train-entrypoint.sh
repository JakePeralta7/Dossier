#!/bin/sh
# Compose mounts the Postgres password as a file secret instead of putting it
# in the environment. The training worker talks to Postgres through psycopg,
# and libpq reads a pgpass file: write the password to a mode-600 temp file and
# export PGPASSFILE (PGPASSWORD would sit in the process environment).
set -eu

secret="${DOSSIER_DATABASE_PASSWORD_FILE:-}"
if [ -z "$secret" ]; then
    echo "train-entrypoint: DOSSIER_DATABASE_PASSWORD_FILE is not set" >&2
    exit 1
fi
if [ ! -r "$secret" ]; then
    echo "train-entrypoint: cannot read DOSSIER_DATABASE_PASSWORD_FILE ($secret)" >&2
    exit 1
fi

password="$(cat "$secret")"
# Trim leading/trailing whitespace, matching app/config.py's `.strip()`.
password="${password#"${password%%[![:space:]]*}"}"
password="${password%"${password##*[![:space:]]}"}"
if [ -z "$password" ]; then
    echo "train-entrypoint: DOSSIER_DATABASE_PASSWORD_FILE ($secret) is empty" >&2
    exit 1
fi

# pgpass fields are colon-separated: escape backslashes first, then colons.
password="$(printf '%s' "$password" | sed -e 's/\\/\\\\/g' -e 's/:/\\:/g')"

umask 077
passfile="$(mktemp "${TMPDIR:-/tmp}/dossier-pgpass.XXXXXX")"
trap 'rm -f "$passfile"' EXIT
# "*" matches any host/port/database/user, so the entrypoint needs no DSN.
printf '*:*:*:*:%s\n' "$password" > "$passfile"
chmod 600 "$passfile"
# An inherited PGPASSWORD (even empty) takes precedence over the passfile.
unset PGPASSWORD
PGPASSFILE="$passfile"
export PGPASSFILE

# exec replaces the shell: the passfile stays for the process lifetime and the
# container's /tmp disappears with it.
exec "$@"
