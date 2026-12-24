-- Test-only bootstrap. Never mounted by the production Compose file.
--
-- `docker compose -p dossier-test -f compose.yaml -f compose.override.yaml -f compose.test.yaml up
-- postgres` runs Docker's entrypoint scripts only when the pgdata volume is
-- fresh. The test database itself is created empty; revision 0001 creates the
-- extensions inside it when the suite runs `alembic upgrade head`.
CREATE DATABASE dossier_test;
