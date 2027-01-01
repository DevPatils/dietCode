"""What is on screen while a command runs, and while a reply is being written."""

from __future__ import annotations

import io
import re
import time

import pytest
from rich.console import Console
from rich.live import Live

from agent.sandbox import DockerExecutor, LocalExecutor
from agent.ui import LIVE_LINES, Renderer, finished_blocks, last_lines, markdown
from tests.test_sandbox import requires_docker

SLOW = "import time; print('first'); time.sleep(1.5); print('second')"


def terminal(width: int = 80) -> Console:
    return Console(file=io.StringIO(), force_terminal=True, width=width, height=30, no_color=True)


def screen(console: Console) -> str:
    """What is left once everything drawn has been drawn over: a small terminal."""
    lines, row, col = [""], 0, 0
    for part in re.findall(r"\x1b\[[0-9;?]*[A-Za-z]|\n|\r|[^\x1b\n\r]+", console.file.getvalue()):
        if part == "\n":
            row, col = row + 1, 0
            lines += [""] * (row + 1 - len(lines))
        elif part == "\r":
            col = 0
        elif part.endswith("A") and part[0] == "\x1b":
            row = max(0, row - int(part[2:-1] or 1))
        elif part == "\x1b[2K":
            lines[row] = ""
        elif part[0] != "\x1b":
            line = lines[row].ljust(col)
            lines[row] = line[:col] + part + line[col + len(part) :]
            col += len(part)
    return "\n".join(line.rstrip() for line in lines).strip()


def stream(text: str, console: Console, size: int = 3) -> str:
    renderer = Renderer(console)
    for i in range(0, len(text), size):
        renderer.on_event("assistant_delta", {"text": text[i : i + size]})
    renderer.close()
    return screen(console)


# -- a command's output, as it comes -------------------------------------------


def watch(executor, command, **kwargs):
    seen = []
    executor.on_output = lambda text: seen.append((time.monotonic(), text))
    return executor.run_shell(command, **kwargs), seen


def check_live(executor):
    result, seen = watch(executor, f'python -c "{SLOW}"', timeout=30)
    assert result.stdout.split() == ["first", "second"] and result.exit_code == 0
    when = {word: at for at, text in seen for word in text.split()}
    assert when["second"] - when["first"] > 0.7, "it all came at the end"


def test_output_is_shown_while_the_command_runs(tmp_path):
    check_live(LocalExecutor(tmp_path))


@requires_docker
def test_output_is_shown_while_the_command_runs_in_a_container():
    with DockerExecutor() as box:
        check_live(box)
        result, _ = watch(box, "echo out; echo err >&2; exit 3")
        assert (result.stdout, result.stderr, result.exit_code) == ("out\n", "err\n", 3)
        result, _ = watch(box, "echo before; sleep 20", timeout=1)
        assert result.timed_out and result.stdout == "before\n"


def test_watching_does_not_change_the_result(tmp_path):
    code = "import sys; print('o' * 200000); print('e', file=sys.stderr); sys.exit(3)"
    plain = LocalExecutor(tmp_path).run_shell(f'python -c "{code}"')
    watched, seen = watch(LocalExecutor(tmp_path), f'python -c "{code}"')
    assert plain == watched and plain.exit_code == 3 and len(plain.stdout) > 200_000
    assert sum(len(text) for _, text in seen) == len(plain.stdout) + len(plain.stderr)


def test_a_letter_split_between_two_reads_is_not_broken(tmp_path):
    code = (
        "import sys, time; w = sys.stdout.buffer; w.write(b'\\xc3'); w.flush(); "
        "time.sleep(0.5); w.write(b'\\xa9'); w.flush()"
    )
    (tmp_path / "split.py").write_text(code)
    result, seen = watch(LocalExecutor(tmp_path), "python split.py")
    assert result.stdout == "é" and "".join(text for _, text in seen) == "é"


def test_what_was_printed_before_the_time_limit_is_kept(tmp_path):
    result, _ = watch(
        LocalExecutor(tmp_path),
        "python -c \"import time; print('before'); time.sleep(20)\"",
        timeout=2,
    )
    assert result.timed_out and result.exit_code == 124 and "before" in result.stdout


@pytest.mark.parametrize(
    "output, expected",
    [
        ("a\nb\n", ["a", "b"]),
        ("10%\r50%\r100%", ["100%"]),
        ("10%\r50%\r", ["50%"]),
        ("a\r\nb\r\n", ["a", "b"]),
        ("\x1b[32mok\x1b[0m\x1b[2K\x1b]0;title\x07", ["ok"]),
        ("\n\nContinue? [y/N] ", ["Continue? [y/N]"]),
        ("".join(f"{i}\n" for i in range(50)), [str(i) for i in range(50)][-LIVE_LINES:]),
    ],
)
def test_the_last_lines_of_a_running_command(output, expected):
    assert last_lines(output) == expected


def test_running_output_is_drawn_and_then_goes_away():
    console = terminal()
    renderer = Renderer(console)
    renderer.on_event("tool_call", {"name": "run_shell", "arguments": {"command": "npm i"}})
    renderer.on_output("[/] fetching\n" + "x" * 300)
    time.sleep(0.3)
    assert "[/] fetching" in console.file.getvalue()
    renderer.on_event("tool_result", {"name": "run_shell", "output": "exit_code: 0\nadded 3"})
    renderer.close()
    assert "added 3" in screen(console) and "fetching" not in screen(console)


def test_only_commands_show_their_output():
    # In a container a search is a shell command too, and its raw output is noise.
    renderer = Renderer(terminal())
    renderer.on_output("nothing is running")
    renderer.on_event("tool_call", {"name": "search", "arguments": {"pattern": "x"}})
    renderer.on_output("a.py:1:x\n")
    assert not renderer._output
    renderer.close()


# -- a reply, as it is written --------------------------------------------------

REPLY = """Here is **what** I did:

1. Made `app.py`

   ```python
   app = Flask(__name__)

   app.run()
   ```

2. Ran it

| File | Lines |
|---|---|
| app.py | 12 |

Open [the page](http://localhost:5000) and add a <div> there.
"""


@pytest.mark.parametrize("size", [1, 3, 50, 10_000])
def test_a_streamed_reply_is_formatted_and_shown_once(size):
    text = stream(REPLY, terminal(), size)
    assert "**" not in text and "```" not in text and "|---" not in text
    for once in ("what I did", "Made app.py", "app.run()", "2 Ran it", "<div>", "writing"):
        assert text.count(once) == (once != "writing"), once
    assert "http://localhost:5000" in text


def test_redrawing_never_wipes_out_what_was_printed(monkeypatch):
    """Rich works out how far up to go, then draws. Something else drawing between the
    two moved the cursor, and a finished block was erased. Make that gap long."""
    work_out = Live.process_renderables

    def slowly(self, renderables):
        done = work_out(self, renderables)
        time.sleep(0.002)
        return done

    monkeypatch.setattr(Live, "process_renderables", slowly)
    monkeypatch.setattr("agent.ui.REDRAW_SECONDS", 0.001)
    text = stream(REPLY, terminal(), 1)
    for once in ("what I did", "Made app.py", "app.run()", "2 Ran it", "app.py  12", "<div>"):
        assert text.count(once) == 1, text


def test_streamed_and_whole_look_the_same():
    whole = terminal()
    whole.print(markdown(REPLY))
    assert stream(REPLY, terminal()).split() == screen(whole).split()


def test_a_reply_taller_than_the_window_is_shown_whole_and_once():
    reply = "```\n" + "".join(f"line-{i}.\n" for i in range(120)) + "```\n"
    text = stream(reply, terminal(), 40)
    assert [text.count(f"line-{i}.") for i in range(120)] == [1] * 120


def test_headings_are_on_the_left_with_one_blank_line_between_blocks():
    text = stream("# Plan\n\nTwo things:\n\n- a\n- b\n\n## Next\n\nDone.\n", terminal(), 1)
    assert text == "Plan\n\nTwo things:\n\n • a\n • b\n\nNext\n\nDone."


def test_a_reply_is_visible_before_it_is_finished():
    console = terminal()
    renderer = Renderer(console)
    renderer.on_event("assistant_delta", {"text": "still writing thi"})
    time.sleep(0.3)
    assert "still writing thi" in console.file.getvalue()
    renderer.close()


def test_two_replies_with_a_command_between_them():
    console = terminal()
    renderer = Renderer(console)
    renderer.on_event("assistant_delta", {"text": "Looking."})
    renderer.on_event("tool_call", {"name": "run_shell", "arguments": {"command": "ls"}})
    renderer.on_event("assistant_delta", {"text": "Found it."})
    renderer.close()
    text = screen(console)
    assert text.index("Looking.") < text.index("ls") < text.index("Found it.")


def test_a_reply_going_to_a_file_is_left_alone():
    console = Console(file=io.StringIO(), width=80)
    renderer = Renderer(console)
    for part in ("**a**", "\n\n[/] b"):
        renderer.on_event("assistant_delta", {"text": part})
    renderer.close()
    assert console.file.getvalue() == "**a**\n\n[/] b\n"


def test_line_breaks_and_escape_codes():
    text = stream("Run:\npython app.py\n\x1b[2Jhidden", terminal())
    assert text.splitlines()[:2] == ["Run:", "python app.py"] and "\\x1b[2J" in text


@pytest.mark.parametrize(
    "text, done",
    [
        ("one", ""),
        ("one\n\n", ""),
        ("one\n\ntw", ""),  # could still turn out to be anything
        ("one\n\ntwo\n", "one\n\n"),
        ("1. a\n\n2", ""),
        ("1. a\n\n2. b\n", ""),
        ("```\na\n\nb\n", ""),
        ("```\na\n```\nafter\n", "```\na\n```\n"),
    ],
)
def test_only_finished_blocks_are_printed_for_good(text, done):
    assert text[: finished_blocks(text)] == done
