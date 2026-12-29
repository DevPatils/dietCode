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

from .sandbox import DEFAULT_TIMEOUT, Executor, SandboxError, ShellResult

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

    def refusal(self, plain: str) -> str:
        """What to tell the model after a no.

        Not the user's words themselves: a model rightly distrusts orders found
        in tool output, and one ignored a typed correction for that reason. The
        loop sends them as a user message instead, via `take_replies`.
        """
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
    (re.compile(r"\brm\s+(-\w*[rf]\w*\s+)+"), "recursive or forced delete"),
    (re.compile(r"\bfind\b[^|;&]*\s-delete\b"), "deletes every file it finds"),
    (re.compile(r"\b(sudo|su)\b"), "runs as another user"),
    (re.compile(r"\b(mkfs|fdisk|dd)\b"), "writes raw devices"),
    (re.compile(r"\b(shutdown|reboot|halt)\b"), "stops the machine"),
    (re.compile(r"(curl|wget)[^|;&]*\|\s*(ba)?sh"), "pipes the network into a shell"),
    (re.compile(r"\bchmod\s+(-\w+\s+)*777\b"), "makes files world-writable"),
    (re.compile(r"\bgit\s+push\b[^|;&]*--force"), "force-pushes"),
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
    return program in _READ_ONLY_PROGRAMS and _arguments_read_only(program, parts[1:])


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
    """

    MANUAL = "manual"            # ask before anything that changes state
    ACCEPT_EDITS = "accept-edits"  # file writes go through; commands still ask
    PLAN = "plan"                # nothing executes; the turn produces a plan
    AUTO = "auto"                # ask for nothing


MODE_HELP = {
    Mode.MANUAL: "ask before every command and every write",
    Mode.ACCEPT_EDITS: "write files freely, still ask before running commands",
    Mode.PLAN: "read and think, but change nothing",
    Mode.AUTO: "do everything without asking",
}


@dataclass
class Policy:
    """What to do without asking."""

    # Read-only commands and reads inside the working directory are the bulk of
    # what an agent does; prompting for each makes the tool unusable.
    auto_allow_read_only: bool = True
    auto_allow_reads: bool = True
    # Approve everything, no prompts. Named to be hard to type by accident.
    yes_to_everything: bool = False
    mode: Mode = Mode.MANUAL

    @classmethod
    def for_mode(cls, mode: Mode | str) -> Policy:
        mode = Mode(mode)
        return cls(yes_to_everything=mode is Mode.AUTO, mode=mode)

    @property
    def writes_need_approval(self) -> bool:
        return self.mode is Mode.MANUAL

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
    ):
        self._inner = inner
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
        if self.policy.yes_to_everything:
            return True
        if (
            request.action == "write"
            and not request.outside_root
            and not self.policy.writes_need_approval
        ):
            # accept-edits: writes inside the working directory go through,
            # because snapshots make them recoverable. Outside it they do not
            # -- nothing about this mode says "edit the rest of the disk".
            self.approved.append(request)
            return True
        if request.remember_keys <= self._remembered:
            return True
        if (
            request.risk is Risk.READ_ONLY
            and not request.outside_root
            and self.policy.auto_allow_read_only
        ):
            return True

        decision = self._approver(request)
        if decision is Decision.ALWAYS:
            self._remembered |= request.remember_keys
        if decision is Decision.NO:
            self.denied_count += 1
            if request.reply:
                self._replies.append(request.reply)
            return False
        self.approved.append(request)
        return True

    # -- Executor -----------------------------------------------------------

    def run_shell(self, command: str, timeout: int = DEFAULT_TIMEOUT) -> ShellResult:
        risk, why = classify(command)
        request = Request(
            action="run", detail=command, risk=risk, root=str(self.root)
        )
        if not self._permitted(request):
            return ShellResult(
                stdout="",
                stderr=(
                    "Plan mode: nothing may be run or changed. Describe what you "
                    "would do instead, then stop."
                    if self.policy.read_only
                    else request.refusal(
                        "Denied by the user. Do not retry this command; either "
                        "explain why it is needed or try a different approach."
                    )
                ),
                exit_code=DENIED_EXIT_CODE,
            )
        del why
        return self._inner.run_shell(command, timeout=timeout)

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
                f"Plan mode: {path} was not written. Nothing may be changed this "
                f"turn -- describe the change instead."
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
            raise SandboxError(request.refusal(f"deleting {path} was denied by the user"))
        self._inner.delete_file(path)

    def environment(self) -> str:
        return self._inner.environment()

    def close(self) -> None:
        self._inner.close()


def deny_all(request: Request) -> Decision:
    """Approver for when nobody can be asked -- piped input, or a script.

    Denying is the only safe default: silently approving because stdin is not a
    terminal is how an automated run quietly rewrites someone's home directory.
    """
    del request
    return Decision.NO
