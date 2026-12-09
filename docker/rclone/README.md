# rclone configuration

`compose.s3.yaml` and `compose.smb.yaml` mount this directory's `rclone.conf`
file at `/config/rclone/rclone.conf` and expect it to exist here. The file is
gitignored because it contains credentials.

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

Example for an SMB share (use `rclone obscure <password>` for `pass`):

```ini
[smb]
type = smb
host = truenas.elad.net
user = dossier-ro
pass = change-me
```

Create `rclone.conf` locally, then:

```bash
S3_REMOTE=s3:podcast-media \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.s3.yaml up -d

SMB_REMOTE=smb:Media/Podcasts \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.smb.yaml up -d
```

Use read-only accounts. The sidecars mount the bucket/share read-only at
`/media/s3` and `/media/podcasts`; Dossier stores the root names `archive` and
`podcasts` with a path such as `Pottercast/S7/E10`.
