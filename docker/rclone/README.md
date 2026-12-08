# rclone configuration

`compose.s3.yaml` mounts this directory at `/config/rclone` and expects a
`rclone.conf` here. The file is gitignored because it contains credentials.

Example for a MinIO/TrueNAS S3 endpoint:

```ini
[s3]
type = s3
provider = Other
access_key_id = dossier-ro
secret_access_key = change-me
endpoint = https://truenas.elad.net:9000
region = us-east-1
```

Create `rclone.conf` locally, then:

```bash
S3_REMOTE=s3:podcast-media \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.s3.yaml up -d
```

Use a read-only access key. The sidecar mounts the bucket read-only at
`/media/s3`; Dossier stores the root name `archive` and a path such as
`Pottercast/S7/E10`.
