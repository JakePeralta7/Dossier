"""FilmCraft CLI runner: drains, process-group kills and JSONL scripts.

The fake CLI is a generated Python script (never a shell), invoked through the
real runner. On Windows a shebang script is not directly executable, so the
runner's binary is the interpreter and the script is its first argument; every
tested argument is still one argv element through ``Popen``.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from app.edit.errors import (
    FilmCraftCommandError,
    FilmCraftError,
    FilmCraftTimeout,
    FilmCraftVersionError,
)
from app.edit.runner import FilmCraftResult, FilmCraftRunner, exec_args

FAKE_CLI = r'''
"""Stand-in for filmcraft-cli used by the runner tests (never a shell)."""

import json
import os
import subprocess
import sys
import time


def out(text):
    # The real CLI writes UTF-8 bytes regardless of the Windows locale.
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.buffer.flush()


def err(text):
    sys.stderr.buffer.write(text.encode("utf-8"))
    sys.stderr.buffer.flush()


def main(argv):
    if argv[:1] == ["--version"]:
        out("filmcraft-cli " + os.environ.get("FAKE_CLI_VERSION", "0.21.1") + "\n")
        return 0
    if argv[:1] == ["argv"]:
        out(json.dumps(argv[1:], ensure_ascii=False) + "\n")
        return 0
    if argv[:1] == ["sleep"]:
        with open(argv[2], "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
            handle.flush()
        time.sleep(float(argv[1]))
        return 0
    if argv[:1] == ["spawn"]:
        # A grandchild that inherits the pipes and the process group, like
        # ffmpeg under the real CLI, and ignores SIGTERM so only a group-wide
        # SIGKILL (or taskkill /T) can stop it. The parent publishes its pid.
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
            ]
        )
        with open(argv[1], "w", encoding="utf-8") as handle:
            handle.write(str(child.pid))
            handle.flush()
        time.sleep(60)
        return 0
    if argv[:1] == ["emit"]:
        tail = "" if os.environ.get("FAKE_NO_NEWLINE") else "\n"
        out("\ufeff" + os.environ.get("FAKE_STDOUT", "out") + tail)
        err(os.environ.get("FAKE_STDERR", "err") + "\n")
        return int(os.environ.get("FAKE_EXIT", "0"))
    if argv[:1] == ["run"] and len(argv) > 1 and argv[1] == "-":
        raw = sys.stdin.buffer.read()
        record = os.environ.get("FAKE_SCRIPT_LOG")
        if record:
            with open(record, "wb") as handle:
                handle.write(raw)
        fail_at = int(os.environ.get("FAKE_FAIL_AT", "0"))
        for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            if fail_at and number == fail_at:
                err("filmcraft-cli: line %d: fake failure\n" % number)
                return 1
            command = json.loads(line)
            out(
                json.dumps(
                    {"id": command.get("id"), "line": number, "ok": True, "result": {}},
                    ensure_ascii=False,
                )
                + "\n"
            )
        return 0
    err("fake cli: unsupported %r\n" % (argv,))
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
'''


class FakeCliRunner(FilmCraftRunner):
    """The real runner with the generated fake CLI as the child."""

    def __init__(
        self, script: Path, *, env: Mapping[str, str] | None = None
    ) -> None:
        super().__init__(sys.executable, env=env)
        self.script = str(script)

    async def run(
        self,
        args: Sequence[str],
        *,
        timeout_s: float,
        log_path: Path | None = None,
        stdin_text: str | None = None,
    ) -> FilmCraftResult:
        return await super().run(
            [self.script, *args],
            timeout_s=timeout_s,
            log_path=log_path,
            stdin_text=stdin_text,
        )


@pytest.fixture
def fake_cli(tmp_path: Path) -> Path:
    script = tmp_path / "fake_filmcraft_cli.py"
    script.write_text(FAKE_CLI, encoding="utf-8")
    return script


async def _wait_for_pid(path: Path, timeout_s: float = 20.0) -> int:
    """Wait until ``path`` holds a pid (it is created before it is written)."""

    deadline = time.monotonic() + timeout_s
    while True:
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        if text:
            return int(text)
        if time.monotonic() > deadline:
            raise AssertionError(f"{path} never received a pid")
        await asyncio.sleep(0.02)


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in completed.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        # A zombie has released its resources; init/subreaper reaps it shortly.
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        state = stat[stat.rindex(")") + 2 :].split(" ", 1)[0]
        return state != "Z"
    except (OSError, ValueError):
        return True


async def _wait_pid_gone(pid: int, timeout_s: float = 10.0) -> None:
    """Assert a killed process eventually disappears (bounded, no psutil)."""

    deadline = time.monotonic() + timeout_s
    while _pid_alive(pid):
        if time.monotonic() > deadline:
            raise AssertionError(f"pid {pid} survived the kill")
        await asyncio.sleep(0.05)


async def test_version_parses(fake_cli: Path) -> None:
    assert await FakeCliRunner(fake_cli).version() == "0.21.1"


async def test_ensure_version_accepts_the_pin(fake_cli: Path) -> None:
    await FakeCliRunner(fake_cli).ensure_version("0.21.1")


async def test_ensure_version_rejects_a_mismatch(fake_cli: Path) -> None:
    runner = FakeCliRunner(fake_cli, env={"FAKE_CLI_VERSION": "9.9.9"})
    with pytest.raises(FilmCraftVersionError, match="does not match"):
        await runner.ensure_version("0.21.1")


async def test_version_rejects_unparsable_output(fake_cli: Path) -> None:
    runner = FakeCliRunner(fake_cli, env={"FAKE_CLI_VERSION": "not-a-version"})
    with pytest.raises(FilmCraftVersionError, match="cannot parse"):
        await runner.version()


async def test_missing_binary_is_a_filmcraft_error(tmp_path: Path) -> None:
    runner = FilmCraftRunner(tmp_path / "no-such-filmcraft-cli")
    with pytest.raises(FilmCraftError):
        await runner.version()


async def test_run_returns_parsed_jsonl_lines(fake_cli: Path) -> None:
    results = await FakeCliRunner(fake_cli).run_script(
        [{"id": "a", "params": {}}, {"id": "b", "params": {"x": 1}}],
        timeout_s=30,
    )

    assert [line["id"] for line in results] == ["a", "b"]
    assert [line["line"] for line in results] == [1, 2]
    assert all(line["ok"] is True for line in results)


async def test_run_script_names_the_failing_line_and_stderr(fake_cli: Path) -> None:
    runner = FakeCliRunner(fake_cli, env={"FAKE_FAIL_AT": "2"})

    with pytest.raises(FilmCraftCommandError) as caught:
        await runner.run_script(
            [{"id": "first"}, {"id": "second"}, {"id": "third"}], timeout_s=30
        )

    error = caught.value
    assert error.line == 2
    assert error.exit_code == 1
    assert "second" in str(error)
    assert "fake failure" in str(error)
    assert "fake failure" in error.stderr_tail


async def test_utf8_output_with_a_bom_is_decoded(fake_cli: Path) -> None:
    runner = FakeCliRunner(fake_cli, env={"FAKE_STDOUT": '{"name": "שלום עולם"}'})

    result = await runner.run(["emit"], timeout_s=30)

    assert result.exit_code == 0
    assert not result.stdout.startswith("\ufeff")
    assert result.lines == [{"name": "שלום עולם"}]


async def test_nonzero_exit_is_returned_not_raised(fake_cli: Path) -> None:
    runner = FakeCliRunner(fake_cli, env={"FAKE_EXIT": "3", "FAKE_STDERR": "boom"})

    result = await runner.run(["emit"], timeout_s=30)

    assert result.exit_code == 3
    assert "boom" in result.stderr


async def test_arguments_are_passed_literally(fake_cli: Path) -> None:
    literal = ["a;b", "two words", "quote'and\"double"]

    result = await FakeCliRunner(fake_cli).run(
        ["argv", *literal], timeout_s=30
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout) == literal


async def test_timeout_kills_the_child(fake_cli: Path, tmp_path: Path) -> None:
    pidfile = tmp_path / "timeout.pid"
    runner = FakeCliRunner(fake_cli)
    task = asyncio.create_task(
        runner.run(["sleep", "60", str(pidfile)], timeout_s=2.0)
    )
    pid = await _wait_for_pid(pidfile)
    started = time.monotonic()

    with pytest.raises(FilmCraftTimeout):
        await task

    assert time.monotonic() - started < 15
    await _wait_pid_gone(pid)


async def test_cancellation_kills_the_child(fake_cli: Path, tmp_path: Path) -> None:
    pidfile = tmp_path / "cancel.pid"
    task = asyncio.create_task(
        FakeCliRunner(fake_cli).run(["sleep", "60", str(pidfile)], timeout_s=60)
    )
    pid = await _wait_for_pid(pidfile)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _wait_pid_gone(pid)


async def test_timeout_kills_the_grandchild(fake_cli: Path, tmp_path: Path) -> None:
    pidfile = tmp_path / "grandchild-timeout.pid"
    task = asyncio.create_task(
        FakeCliRunner(fake_cli).run(["spawn", str(pidfile)], timeout_s=2.0)
    )
    grandchild = await _wait_for_pid(pidfile)

    with pytest.raises(FilmCraftTimeout):
        await task

    await _wait_pid_gone(grandchild)


async def test_cancellation_kills_the_grandchild(
    fake_cli: Path, tmp_path: Path
) -> None:
    pidfile = tmp_path / "grandchild-cancel.pid"
    task = asyncio.create_task(
        FakeCliRunner(fake_cli).run(["spawn", str(pidfile)], timeout_s=60)
    )
    grandchild = await _wait_for_pid(pidfile)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _wait_pid_gone(grandchild)


async def test_log_file_receives_both_streams(fake_cli: Path, tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "filmcraft.log"
    runner = FakeCliRunner(
        fake_cli, env={"FAKE_STDOUT": "hello out", "FAKE_STDERR": "hello err"}
    )

    await runner.run(["emit"], timeout_s=30, log_path=log_path)

    text = log_path.read_text(encoding="utf-8")
    assert "hello out\n" in text
    assert "hello err\n" in text

    # The log appends across runs instead of overwriting.
    await runner.run(["emit"], timeout_s=30, log_path=log_path)
    assert log_path.read_text(encoding="utf-8").count("hello out") == 2


async def test_log_separates_stdout_from_stderr(
    fake_cli: Path, tmp_path: Path
) -> None:
    """A stdout without a trailing newline must not glue to stderr."""
    log_path = tmp_path / "filmcraft.log"
    runner = FakeCliRunner(
        fake_cli,
        env={
            "FAKE_STDOUT": "out",
            "FAKE_STDERR": "err",
            "FAKE_NO_NEWLINE": "1",
        },
    )

    await runner.run(["emit"], timeout_s=30, log_path=log_path)

    text = log_path.read_text(encoding="utf-8")
    assert "out\nerr\n" in text
    assert "outerr" not in text


async def test_log_write_failure_does_not_mask_the_result(
    fake_cli: Path, tmp_path: Path
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    result = await FakeCliRunner(fake_cli, env={"FAKE_STDOUT": "kept"}).run(
        ["emit"], timeout_s=30, log_path=blocker / "nested" / "run.log"
    )

    assert result.exit_code == 0
    assert "kept" in result.stdout


async def test_log_write_failure_does_not_mask_a_timeout(
    fake_cli: Path, tmp_path: Path
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    with pytest.raises(FilmCraftTimeout):
        await FakeCliRunner(fake_cli).run(
            ["sleep", "60", str(tmp_path / "log-timeout.pid")],
            timeout_s=1.0,
            log_path=blocker / "nested" / "run.log",
        )


async def test_run_script_writes_utf8_jsonl(fake_cli: Path, tmp_path: Path) -> None:
    script_log = tmp_path / "script.jsonl"
    runner = FakeCliRunner(fake_cli, env={"FAKE_SCRIPT_LOG": str(script_log)})
    commands = [{"id": "a", "params": {"name": "פרק 1"}}]

    results = await runner.run_script(commands, timeout_s=30)

    assert results == [{"id": "a", "line": 1, "ok": True, "result": {}}]
    raw = script_log.read_bytes().decode("utf-8")
    assert raw == json.dumps(commands[0], ensure_ascii=False) + "\n"


async def test_run_script_handles_an_empty_script(
    fake_cli: Path, tmp_path: Path
) -> None:
    script_log = tmp_path / "script.jsonl"
    runner = FakeCliRunner(fake_cli, env={"FAKE_SCRIPT_LOG": str(script_log)})

    assert await runner.run_script([], timeout_s=30) == []
    assert script_log.read_bytes() == b""


def test_exec_args_builds_an_argv_list() -> None:
    assert exec_args("file.newBin") == ["exec", "file.newBin"]
    assert exec_args("file.newBin", {"name": "Selects; 2"}) == [
        "exec",
        "file.newBin",
        '{"name": "Selects; 2"}',
    ]
