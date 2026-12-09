#!/bin/sh
# Compose mounts the Postgres password as a file secret instead of putting it
# in the environment. The training worker talks to Postgres through psycopg,
# and libpq reads PGPASSWORD when the DSN has no password: export it here.
set -eu

if [ -n "${DOSSIER_DATABASE_PASSWORD_FILE:-}" ] && [ -r "${DOSSIER_DATABASE_PASSWORD_FILE}" ]; then
    PGPASSWORD="$(cat "${DOSSIER_DATABASE_PASSWORD_FILE}")"
    export PGPASSWORD
fi

exec "$@"
