"""Consent gate for running against a real working directory.

Docker gives *containment*: the agent can do anything, and none of it reaches
you. Running in your own cwd has no containment, so the protection has to be
*consent* -- you see each action before it happens and approve it.

Be clear about what this is not. A shell command can `cd ..` or write an
absolute path, and no amount of string inspection reliably stops that. The gate
is a prompt, not a jail. Path containment here catches honest mistakes; the
approval prompt is what catches the rest. For untrusted work, use the sandbox.

Classification exists only to cut prompt fatigue: obviously read-only commands
run without asking, everything else asks. Misreading a command as read-only
would be the damaging direction, so the allowlist is small and, in a compound
command, the strictest segment decides.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from .sandbox import DEFAULT_TIMEOUT, Executor, SandboxError, ShellResult

if TYPE_CHECKING:
    from .background import Background

# Exit code shells use for "permission denied"; the model reads it as a normal
# failed command rather than a crash.
DENIED_EXIT_CODE = 126


class Risk(StrEnum):
    READ_ONLY = "read-only"
    MODIFIES = "modifies files"
    DANGEROUS = "dangerous"


class Decision(StrEnum):
    ONCE = "once"
    ALWAYS = "always"
    NO = "no"


@dataclass
class Request:
    """One action awaiting approval."""

    action: str  # run | write | read | delete
    detail: str  # the command, or the path
    risk: Risk
    outside_root: bool = False
    root: str = ""
    folder: str = ""  # for a request outside the root: the folder it is about
    reply: str = ""  # what the user typed instead of yes or no
    why: str = ""  # what a command does, or why auto mode is asking
    blocked: bool = False  # refused by auto mode rather than by the user

    def refusal(self, plain: str) -> str:
        """What to tell the model after a no.

        Not the user's words themselves: a model rightly distrusts orders found
        in tool output, and one ignored a typed correction for that reason. The
        loop sends them as a user message instead, via `take_replies`.
        """
        if self.blocked:
            return (
                f"Auto mode blocked this: {self.why}. The user was not asked. Do not "
                f"look for another way to do the same thing. Carry on without it if "
                f"you can, otherwise tell the user what needs doing and why."
            )
        if not self.reply:
            return plain
        return "Not done. The user sent a message instead of approving; read it next."

    @property
    def remember_keys(self) -> frozenset[str]:
        """What "always allow" should cover.

        Keyed by program rather than by the exact string: remembering a whole
        command line would mean approving `ls -la` and being asked again for
        `ls -l`. A compound command needs every one of its programs approved,
        or allowing `ls` would also allow `ls && rm -r src`.

        File access inside the working directory is one key. Outside it, each
        folder is its own, so approving edits to the project never approves
        edits to the rest of the disk.
        """
        if self.action == "run":
            programs = command_programs(self.detail)
            if programs is None:
                return frozenset({f"exact:{self.detail}"})
            return frozenset(f"run:{program}" for program in programs)
        if self.outside_root:
            return frozenset({f"{self.action}:{self.folder or self.detail}"})
        return frozenset({f"{self.action}:*"})

    @property
    def remember_label(self) -> str:
        """The same thing in words, for the prompt. Must never promise less
        than `remember_keys` grants."""
        if self.action == "run":
            programs = command_programs(self.detail)
            if programs is None:
                return "this exact command"
            return " and ".join(f"`{p}`" for p in programs) + " commands"
        what = {"write": "file edits", "read": "reading files", "delete": "deleting files"}[
            self.action
        ]
        if self.outside_root:
            return f"{what} in {self.folder or self.detail}"
        return f"all {what} in this project folder"


Approver = Callable[[Request], Decision]
# (command, project folder) -> (allow | block | ask, why). See judge.py.
Judge = Callable[[str, str], tuple[str, str]]


# Commands that cannot change anything. Deliberately short: `sed` and `awk` are
# absent because -i and redirection make them writers, and `python` is absent
# because it runs arbitrary code.
_READ_ONLY_PROGRAMS = {
    "ls", "cat", "head", "tail", "grep", "rg", "find", "pwd", "wc", "stat",
    "file", "tree", "du", "df", "which", "date", "whoami", "echo", "diff",
    "sort", "uniq", "cut", "basename", "dirname", "realpath", "env", "printenv",
    "true", "false", "test", "type", "id", "uname", "hostname", "ps", "man",
}

# `branch`, `remote` and `config` are not here: whether they read or write
# depends on their arguments, so _git_reads_only looks at those.
_READ_ONLY_GIT = {
    "status", "diff", "log", "show", "ls-files", "rev-parse", "describe", "blame",
}

_FIND_ACTIONS = {
    "-delete", "-exec", "-execdir", "-ok", "-okdir",
    "-fprint", "-fprint0", "-fprintf", "-fls",
}

# Patterns worth naming explicitly in the prompt, so an approval is informed.
_DANGEROUS = [
    (
        re.compile(r"\brm\s+(-\w*[rf]\w*\s+)+|\brm\b[^|;&]*\s--(recursive|force)\b"),
        "recursive or forced delete",
    ),
    (re.compile(r"\b(rd|rmdir)\b[^|;&]*\s/s\b", re.I), "deletes a whole folder"),
    (re.compile(r"\b(del|erase)\b[^|;&]*\s/[sqf]\b", re.I), "forced delete"),
    (
        re.compile(r"\b(Remove-Item|ri)\b[^|;&]*\s-(r|fo)\w*", re.I),
        "recursive or forced delete",
    ),
    (re.compile(r"\bformat\s+[a-z]:", re.I), "erases a drive"),
    (re.compile(r"\breg\s+(add|delete|import)\b", re.I), "changes the Windows registry"),
    (re.compile(r"\bfind\b[^|;&]*\s-delete\b"), "deletes every file it finds"),
    (re.compile(r"\b(sudo|su)\b"), "runs as another user"),
    (re.compile(r"\b(mkfs|fdisk|dd)\b"), "writes raw devices"),
    (re.compile(r"\b(shutdown|reboot|halt)\b"), "stops the machine"),
    (re.compile(r"(curl|wget)[^|;&]*\|\s*(ba)?sh"), "pipes the network into a shell"),
    (re.compile(r"\bchmod\s+(-\w+\s+)*777\b"), "makes files world-writable"),
    (re.compile(r"\bgit\s+push\b[^|;&]*\s(--force|-\w*f)"), "force-pushes"),
    (re.compile(r"\bgit\s+clean\b[^|;&]*\s-\w*f"), "deletes files git does not track"),
    (re.compile(r"\b(npm|pnpm|yarn|cargo)\s+publish\b"), "publishes a package"),
    (re.compile(r"\btwine\s+upload\b"), "publishes a package"),
    (re.compile(r"\bgit\s+reset\b[^|;&]*--hard"), "discards local changes"),
    (re.compile(r":\(\)\s*\{.*\|.*&.*\}"), "fork bomb"),
    (re.compile(r">\s*/dev/[sh]d"), "writes to a disk device"),
]

_SEGMENT_SPLIT = re.compile(r"(?:\|\||&&|[;|&\n])")


def _segments(command: str) -> list[str]:
    return [s.strip() for s in _SEGMENT_SPLIT.split(command) if s.strip()]


def primary_program(command: str) -> str:
    """The program a command runs, for display and for 'always allow'."""
    segments = _segments(command)
    if not segments:
        return command.strip()[:20] or "?"
    try:
        parts = shlex.split(segments[0])
    except ValueError:  # unbalanced quotes
        parts = segments[0].split()
    for part in parts:
        # Skip leading VAR=value assignments.
        if "=" in part and not part.startswith("-") and part.split("=")[0].isidentifier():
            continue
        return Path(part).name
    return segments[0].split()[0] if segments[0].split() else "?"


# A program name we can put in front of the user and match on later. Anything
# else (quotes, variables, a Windows path) is remembered as an exact command.
_PLAIN_PROGRAM = re.compile(r"[A-Za-z0-9_][\w.+-]*")
# Substitution, heredocs, escaped quotes, cmd.exe's ^ escape, drive paths: all
# places where this parser and the real shell can disagree about what runs.
_UNCLEAR = re.compile(r"""\$\(|`|<<|[<>]\(|\\["']|\^|\b[A-Za-z]:\\""")
_SHELL_KEYWORDS = {
    "if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done",
    "case", "esac", "function", "select", "time",
}


def command_programs(command: str) -> tuple[str, ...] | None:
    """Every program a command runs, in order, or None if that is unclear.

    None for anything that can hide another command: substitution, subshells,
    shell keywords, unbalanced quotes. Callers must then treat the command as
    a whole rather than reason about its parts.
    """
    if _UNCLEAR.search(command):
        return None
    # cmd.exe, which runs the commands on Windows, does not treat ' as a quote:
    # `echo ' & del x & echo '` is one program to a POSIX parser and runs three.
    if os.name == "nt" and "'" in command:
        return None
    # Quote-aware, unlike _segments: `python -c "a; b"` runs one program.
    lexer = shlex.shlex(command, posix=True, punctuation_chars="();<>|&\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        return None

    programs: list[str] = []
    expecting = True
    for token in tokens:
        if token and set(token) <= set("();<>|&\n"):
            if "(" in token or ")" in token:
                return None
            # `>`, `2>&1` and friends are redirections, not separators.
            if not set(token) & set("<>"):
                expecting = True
            continue
        if not expecting:
            continue
        name, equals, _ = token.partition("=")
        if equals and name.isidentifier():
            continue  # a leading VAR=value
        program = Path(token).name
        if not _PLAIN_PROGRAM.fullmatch(program) or program in _SHELL_KEYWORDS:
            return None
        if program not in programs:
            programs.append(program)
        expecting = False
    return tuple(programs) or None


def _git_reads_only(args: list[str]) -> bool:
    if not args:
        return False
    command, rest = args[0], args[1:]
    if command in _READ_ONLY_GIT:
        # git accepts shortened options, so match the start of --output.
        return not any(a.startswith(("--ou", "--ext")) for a in rest)
    if command == "branch":
        listing = {
            "-a", "-r", "-v", "-vv", "--all", "--remotes", "--verbose",
            "--list", "--show-current", "--merged", "--no-merged",
        }
        return all(a in listing for a in rest)
    if command == "remote":
        return rest in ([], ["-v"]) or rest[0] in ("show", "get-url")
    if command == "config":
        rest = [a for a in rest if a not in ("--global", "--local", "--system")]
        return bool(rest) and rest[0] in ("--get", "--get-all", "--list", "-l")
    return False


def _arguments_read_only(program: str, args: list[str]) -> bool:
    """Whether a normally harmless program is still harmless with these.

    Being on the read-only list is not enough: `find -delete` removes files,
    `env rm x` runs rm, and `sort -o` writes one.
    """
    if program == "find":
        return not any(a in _FIND_ACTIONS for a in args)
    if program == "env":
        return not args
    if program == "sort":
        return not any(
            a.startswith(("--o", "--co")) or re.match(r"-[^-]*o", a) for a in args
        )
    if program == "tree":
        return not any(a.startswith("-o") for a in args)
    if program == "uniq":
        return sum(not a.startswith("-") for a in args) <= 1  # the second is output
    if program == "date":
        return all(a.startswith("+") or a in ("-u", "-R", "-I") for a in args)
    if program == "hostname":
        return all(a in ("-f", "-i", "-I", "-s") for a in args)
    if program == "rg":
        return not any(a.startswith(("--pre", "--hostname-bin")) for a in args)
    if program == "file":
        return not any(a.startswith(("-C", "--compile")) for a in args)
    if program == "man":
        return not any(a.startswith("-") for a in args)
    return True


_CURL_FLAGS = re.compile(r"-[sSiIfv]+|--(silent|show-error|include|head|fail|verbose)")


def _asks_own_machine(args: list[str]) -> bool:
    """Whether a curl only looks at a page served from this computer.

    How the agent checks an app it has just started. Only flags known to send and save
    nothing; the user's own ~/.curlrc is theirs.
    """
    urls = [a for a in args if not a.startswith("-")]
    if len(urls) != 1 or not all(_CURL_FLAGS.fullmatch(a) for a in args if a.startswith("-")):
        return False
    # curl fills in {a,b} and [1-9] itself, and a \\ splits hosts differently.
    if re.search(r"[{}\[\]\\@$%^]", urls[0]):
        return False
    url = urls[0] if "://" in urls[0] else f"http://{urls[0]}"
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and parts.hostname in ("localhost", "127.0.0.1")


def _segment_is_read_only(segment: str) -> bool:
    try:
        parts = shlex.split(segment)
    except ValueError:
        return False
    if not parts:
        return False
    # Any redirection makes it a writer regardless of the program.
    if ">" in segment:
        return False
    program = Path(parts[0]).name
    if program == "git":
        return _git_reads_only(parts[1:])
    if program in ("curl", "curl.exe"):
        return _asks_own_machine(parts[1:])
    return program in _READ_ONLY_PROGRAMS and _arguments_read_only(program, parts[1:])


# Work so ordinary that auto mode need not spend a request asking about it. For
# some programs only certain subcommands qualify: `npm install x` runs whatever
# x's author wrote, and `npm run deploy` goes live.
_ROUTINE_PROGRAMS = {
    "cd", "eslint", "jest", "mkdir", "mypy", "prettier", "pytest", "ruff", "touch",
    "tsc", "vitest",
}
_SCRIPTS = {"build", "format", "lint", "test", "typecheck"}
_ROUTINE_SUBCOMMANDS = {
    "cargo": {"build", "check", "clippy", "fmt", "test"},
    "git": {"add", "commit"},
    "go": {"build", "fmt", "test", "vet"},
    "npm": {"test"},
    "pnpm": {"test"},
    "yarn": {"test"},
}


def _is_routine(command: str) -> bool:
    """Whether auto mode may run this without a second opinion.

    Everything has to be recognised, in every part of the command. Anything
    that names a place outside the folder, or that this parser cannot follow,
    is left for the judge.
    """
    if command_programs(command) is None or ">" in command or "<" in command:
        return False
    if "$" in command or "%" in command:
        return False
    for segment in _segments(command):
        if _segment_is_read_only(segment):
            continue
        try:
            program, *args = shlex.split(segment)
        except ValueError:
            return False
        for arg in args:
            value = arg.split("=")[-1]
            climbs = ".." in re.split(r"[\\/]", value)
            if climbs or value.startswith(("/", "~", "\\")) or ":" in value[:2]:
                return False
        if program in _ROUTINE_PROGRAMS:
            continue
        if program in ("python", "python3", "py"):
            if args[:1] == ["-m"] and args[1:2] in (["pytest"], ["unittest"]):
                continue
            return False
        if program in ("npm", "pnpm", "yarn") and args[:1] == ["run"]:
            if args[1:2] and args[1] in _SCRIPTS:
                continue
            return False
        if not args or args[0] not in _ROUTINE_SUBCOMMANDS.get(program, ()):
            return False
        if program == "git" and any(a.startswith("--") for a in args):
            return False  # --amend rewrites history, --no-verify skips checks
    return True


def classify(command: str) -> tuple[Risk, str]:
    """(risk, why). The strictest segment of a compound command wins."""
    for pattern, reason in _DANGEROUS:
        if pattern.search(command):
            return Risk.DANGEROUS, reason

    # Substitution runs a command wherever it appears, even inside an `echo`.
    if "$(" in command or "`" in command or "<(" in command:
        return Risk.MODIFIES, "runs a command inside another"

    segments = _segments(command)
    if segments and all(_segment_is_read_only(s) for s in segments):
        return Risk.READ_ONLY, "reads only"
    return Risk.MODIFIES, "can change files"


class Mode(StrEnum):
    """How much the agent may do before it has to stop and ask.

    A mode rather than a per-call setting, because the answer to "may I write
    this file" is almost never about the individual file -- it is about how
    much you currently trust the run. Snapshots are what make the looser two
    reasonable: every edit is recoverable with /undo.

    The order is the one shift+tab steps through.
    """

    MANUAL = "manual"
    ACCEPT_EDITS = "accept-edits"
    PLAN = "plan"
    AUTO = "auto"


MODE_LABEL = {
    Mode.MANUAL: "Manual",
    Mode.ACCEPT_EDITS: "Accept edits",
    Mode.PLAN: "Plan",
    Mode.AUTO: "Auto",
}
MODE_HELP = {
    Mode.MANUAL: "asks before edits and most commands",
    Mode.ACCEPT_EDITS: "edits and deletes project files without asking",
    Mode.PLAN: "explores and presents a plan before editing",
    Mode.AUTO: "runs what it judges lower-risk, blocks the rest, rarely asks",
}

PLAN_INSTRUCTIONS = """\
Plan mode is on. You can read files, search, and run commands that only read. \
Every edit and every other command will be refused, so do not try them.
Explore until you know what has to change. Then call task_complete with the plan \
as its summary: which files you will change and how, in order, and how you will \
check the result. Write it as work still to do; nothing has been done yet. The \
user will read it and decide whether you carry it out.
If you need an answer from the user before you can plan, or they only asked a \
question, reply in plain text instead."""


@dataclass
class Policy:
    """What to do without asking."""

    # Read-only commands and reads inside the working directory are the bulk of
    # what an agent does; prompting for each makes the tool unusable.
    auto_allow_read_only: bool = True
    auto_allow_reads: bool = True
    # --yes. Approve everything, no prompts, no judging. Not a mode, so that
    # shift+tab can never land on it by accident.
    yes_to_everything: bool = False
    mode: Mode = Mode.MANUAL

    @classmethod
    def for_mode(cls, mode: Mode | str) -> Policy:
        return cls(mode=Mode(mode))

    def set_mode(self, mode: Mode | str) -> None:
        self.mode = Mode(mode)
        self.yes_to_everything = False

    def next_mode(self) -> Mode:
        modes = list(Mode)
        # From --yes, step onto the strictest rather than past it.
        following = 0 if self.yes_to_everything else modes.index(self.mode) + 1
        self.set_mode(modes[following % len(modes)])
        return self.mode

    @property
    def read_only(self) -> bool:
        """Plan mode: nothing may change, however it is asked for."""
        return self.mode is Mode.PLAN


class PermissionGate:
    """Wraps an Executor and asks before anything that could change your files.

    Denials come back as ordinary tool failures -- an error string or a non-zero
    exit code -- so the model reads them as feedback and adapts, which is the
    same contract every other tool failure follows.
    """

    def __init__(
        self,
        inner: Executor,
        root: str | Path,
        approver: Approver,
        policy: Policy | None = None,
        judge: Judge | None = None,
    ):
        self._inner = inner
        # Auto mode's second opinion. Without one, auto asks instead.
        self.judge = judge
        self.root = Path(root).resolve()
        self._approver = approver
        self.policy = policy or Policy()
        self._remembered: set[str] = set()
        self.denied_count = 0
        self._replies: list[str] = []
        self.approved: list[Request] = []

    def take_replies(self) -> list[str]:
        """What the user typed at a prompt instead of an answer, handed over once."""
        replies, self._replies = self._replies, []
        return replies

    # -- decisions ----------------------------------------------------------

    def _resolve(self, path: str) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        try:
            return candidate.resolve()
        except OSError:
            return candidate

    def _outside_root(self, path: str) -> bool:
        try:
            return not self._resolve(path).is_relative_to(self.root)
        except (OSError, ValueError):
            return True

    def _permitted(self, request: Request) -> bool:
        if self.policy.yes_to_everything:
            return True
        if self.policy.read_only and request.risk is not Risk.READ_ONLY:
            # Plan mode. Refused without asking: the whole point is that this
            # turn cannot change anything, so a prompt would be theatre.
            self.denied_count += 1
            return False
        if self._replies:
            # They have just said to do something else. The rest of this batch
            # was planned before that, so do not ask about it or do it.
            request.reply = self._replies[-1]
            self.denied_count += 1
            return False
        if (
            request.action in ("write", "delete")
            and not request.outside_root
            and self.policy.mode in (Mode.ACCEPT_EDITS, Mode.AUTO)
            and not self._is_git_internal(request.detail)
        ):
            # Inside the working directory these go through, because snapshots
            # make them recoverable. Outside it they do not -- nothing about
            # either mode says "edit the rest of the disk".
            self.approved.append(request)
            return True
        # Before "always allow": a remembered `rm` must not cover `rm -rf`
        # once nobody is looking at each command.
        if self._auto_blocks(request):
            return False
        if request.remember_keys <= self._remembered:
            return True
        if (
            request.risk is Risk.READ_ONLY
            and not request.outside_root
            and self.policy.auto_allow_read_only
        ):
            return True
        if self.policy.mode is Mode.AUTO and request.action == "run":
            verdict = self._judged(request)
            if verdict is not None:
                return verdict

        decision = self._approver(request)
        if decision is Decision.ALWAYS:
            self._remembered |= request.remember_keys
        if decision is Decision.NO:
            self.denied_count += 1
            if request.reply:
                self._replies.append(request.reply)
                if self.judge is not None and hasattr(self.judge, "heard"):
                    self.judge.heard(request.reply)
            return False
        self.approved.append(request)
        return True

    def _is_git_internal(self, path: str) -> bool:
        """Under .git: a hook written there is a command git runs later."""
        try:
            parts = Path(path).relative_to(self.root).parts
        except ValueError:
            return True
        return any(part.lower() == ".git" for part in parts)

    def _auto_blocks(self, request: Request) -> bool:
        """Auto mode's fixed list. No judge, and nothing remembered, overrides it."""
        if (
            self.policy.mode is not Mode.AUTO
            or request.action != "run"
            or request.risk is not Risk.DANGEROUS
        ):
            return False
        request.blocked = True
        self.denied_count += 1
        return True

    def _judged(self, request: Request) -> bool | None:
        """Auto mode's answer for a command, or None to ask the user."""
        if _is_routine(request.detail):
            self.approved.append(request)
            return True
        if self.judge is None:
            request.why = "there is no safety check in this session"
            return None
        decision, reason = self.judge(request.detail, str(self.root))
        if decision == "allow":
            self.approved.append(request)
            return True
        request.why = reason or "it looked risky"
        if decision == "block":
            request.blocked = True
            self.denied_count += 1
            return False
        return None

    # -- Executor -----------------------------------------------------------

    def _refused(self, command: str, note: str = "") -> str | None:
        """Ask about a command. None to go ahead, or what to tell the model."""
        risk, why = classify(command)
        request = Request(
            action="run", detail=command, risk=risk, root=str(self.root), why=why + note
        )
        if self._permitted(request):
            return None
        if self.policy.read_only:
            return (
                "Plan mode: this was not run, because it can change things. "
                "Put it in the plan instead."
            )
        return request.refusal(
            "Denied by the user. Do not retry this command; either "
            "explain why it is needed or try a different approach."
        )

    def run_shell(self, command: str, timeout: int = DEFAULT_TIMEOUT) -> ShellResult:
        refused = self._refused(command)
        if refused is not None:
            return ShellResult(stdout="", stderr=refused, exit_code=DENIED_EXIT_CODE)
        return self._inner.run_shell(command, timeout=timeout)

    def start_background(self, command: str, port: int | None = None) -> str:
        refused = self._refused(command, "; keeps running in the background")
        if refused is not None:
            raise SandboxError(refused)
        return self._inner.start_background(command, port)

    # Not asked about: these only see and stop what was approved above.
    def background(self, id: str) -> Background:
        return self._inner.background(id)

    def list_background(self) -> list[Background]:
        return self._inner.list_background()

    def stop_background(self, id: str) -> None:
        self._inner.stop_background(id)

    def port_open(self, port: int) -> bool:
        return self._inner.port_open(port)

    def read_file(self, path: str) -> str:
        outside = self._outside_root(path)
        if self.policy.auto_allow_reads and not outside:
            return self._inner.read_file(path)
        request = Request(
            action="read",
            detail=str(self._resolve(path)),
            risk=Risk.READ_ONLY,
            outside_root=outside,
            root=str(self.root),
            folder=str(self._resolve(path).parent),
        )
        if not self._permitted(request):
            raise SandboxError(request.refusal(f"reading {path} was denied by the user"))
        return self._inner.read_file(path)

    def list_files(self, root: str = ".", limit: int = 800) -> list[str]:
        # Listing and searching are reads; they follow the same rule as
        # read_file rather than getting their own prompt.
        if self._outside_root(root):
            request = Request(
                action="read", detail=str(self._resolve(root)), risk=Risk.READ_ONLY,
                outside_root=True, root=str(self.root),
                folder=str(self._resolve(root)),
            )
            if not self._permitted(request):
                raise SandboxError(
                    request.refusal(f"listing {root} was denied by the user")
                )
        return self._inner.list_files(root, limit)

    def search(
        self, pattern: str, root: str = ".", glob: str | None = None, limit: int = 200
    ) -> list[str]:
        if self._outside_root(root):
            request = Request(
                action="read", detail=str(self._resolve(root)), risk=Risk.READ_ONLY,
                outside_root=True, root=str(self.root),
                folder=str(self._resolve(root)),
            )
            if not self._permitted(request):
                raise SandboxError(
                    request.refusal(f"searching {root} was denied by the user")
                )
        return self._inner.search(pattern, root, glob, limit)

    def write_file(self, path: str, content: str) -> None:
        outside = self._outside_root(path)
        request = Request(
            action="write",
            detail=str(self._resolve(path)),
            risk=Risk.DANGEROUS if outside else Risk.MODIFIES,
            outside_root=outside,
            root=str(self.root),
            folder=str(self._resolve(path).parent),
        )
        if not self._permitted(request):
            raise SandboxError(
                f"Plan mode: {path} was not written. Put the change in the plan "
                f"instead."
                if self.policy.read_only
                else request.refusal(f"writing {path} was denied by the user")
            )
        self._inner.write_file(path, content)

    def delete_file(self, path: str) -> None:
        outside = self._outside_root(path)
        request = Request(
            action="delete",
            detail=str(self._resolve(path)),
            risk=Risk.DANGEROUS,
            outside_root=outside,
            root=str(self.root),
            folder=str(self._resolve(path).parent),
        )
        if not self._permitted(request):
            raise SandboxError(
                f"Plan mode: {path} was not deleted. Put it in the plan instead."
                if self.policy.read_only
                else request.refusal(f"deleting {path} was denied by the user")
            )
        self._inner.delete_file(path)

    def environment(self) -> str:
        # The mode belongs here because this part of the prompt is rebuilt every
        # turn, so leaving plan mode takes these instructions away again.
        described = self._inner.environment()
        return f"{described}\n\n{PLAN_INSTRUCTIONS}" if self.policy.read_only else described

    def close(self) -> None:
        self._inner.close()


def deny_all(request: Request) -> Decision:
    """Approver for when nobody can be asked -- piped input, or a script.

    Denying is the only safe default: silently approving because stdin is not a
    terminal is how an automated run quietly rewrites someone's home directory.
    """
    del request
    return Decision.NO
