from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from openai import OpenAIError

DEFAULT_MODEL = "gpt-5.4-nano"
DEFAULT_STYLE = "plain"
FULL_MESSAGE_RETRY_LIMIT = 2


class AutomessageError(Exception):
    """Raised for expected CLI failures."""


@dataclass(frozen=True)
class ClipboardBackend:
    name: str
    command: tuple[str, ...]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="automessage",
        description="Generate git commit messages from staged changes.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Generate a full commit message with a body.",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy a shell-ready git commit command to the clipboard.",
    )
    parser.add_argument(
        "--style",
        choices=("plain", "conventional"),
        default=DEFAULT_STYLE,
        help=f"Commit message style to generate (default: {DEFAULT_STYLE}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(override=False)
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        message = generate_commit_message(
            model=args.model,
            full=args.full,
            style=args.style,
        )
        print(message)
        if args.copy:
            copy_to_clipboard(build_commit_command(message, full=args.full))
    except AutomessageError as exc:
        print(f"automessage: {exc}", file=sys.stderr)
        return 1
    except OpenAIError as exc:
        print(f"automessage: OpenAI API request failed: {exc}", file=sys.stderr)
        return 1
    return 0


def generate_commit_message(*, model: str, full: bool, style: str) -> str:
    if not os.environ.get("OPENAI_API_KEY"):
        raise AutomessageError("OPENAI_API_KEY is not set.")

    repo_root = get_repo_root(Path.cwd())
    staged_diff = get_staged_diff(repo_root)
    client = OpenAI()

    instructions = build_instructions(full=full, style=style)
    prompt = build_prompt(staged_diff=staged_diff, full=full, style=style)

    for attempt in range(FULL_MESSAGE_RETRY_LIMIT if full else 1):
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=prompt,
        )
        message = normalize_message(response.output_text, full=full)
        if full and not is_valid_full_message(message):
            if attempt + 1 < FULL_MESSAGE_RETRY_LIMIT:
                prompt = build_prompt(
                    staged_diff=staged_diff,
                    full=True,
                    style=style,
                    retry=True,
                )
                continue
            raise AutomessageError(
                "model returned an invalid full commit message after retry."
            )
        return message

    raise AutomessageError("failed to generate a commit message.")


def build_instructions(*, full: bool, style: str) -> str:
    style_instructions = {
        "plain": (
            "Use plain git commit style: a normal imperative subject line with no "
            "Conventional Commit prefix."
        ),
        "conventional": (
            "Use Conventional Commits style. Start the subject with an appropriate "
            "type prefix such as feat:, fix:, chore:, refactor:, docs:, or test:."
        ),
    }[style]
    if full:
        return (
            "You write git commit messages. Use only the staged diff provided by the "
            "user. Ignore any unstaged or untracked work. Return only a commit "
            "message with this exact structure: a short imperative subject line, "
            "then a blank line, then a concise body explaining the important changes. "
            f"{style_instructions}"
        )
    return (
        "You write git commit messages. Use only the staged diff provided by the "
        "user. Ignore any unstaged or untracked work. Return only a single-line, "
        "imperative git commit subject with no surrounding quotes or bullets. "
        f"{style_instructions}"
    )


def build_prompt(
    *,
    staged_diff: str,
    full: bool,
    style: str,
    retry: bool = False,
) -> str:
    mode = "full subject and body" if full else "single-line subject"
    style_label = "plain git" if style == "plain" else "Conventional Commits"
    retry_line = ""
    if retry:
        retry_line = (
            "\nPrevious output was invalid. The response must contain exactly a "
            "subject line, a blank line, and a non-empty body."
        )
    return (
        f"Write a {style_label} {mode} git commit message for this staged change only."
        f"{retry_line}\n\nStaged diff:\n```diff\n{staged_diff}\n```"
    )


def get_repo_root(cwd: Path) -> Path:
    result = run_git(
        ("rev-parse", "--show-toplevel"),
        cwd=cwd,
        check=False,
    )
    if result.returncode != 0:
        raise AutomessageError("current directory is not inside a git repository.")
    return Path(result.stdout.strip())


def get_staged_diff(repo_root: Path) -> str:
    quiet_result = run_git(
        ("diff", "--cached", "--quiet", "--exit-code"),
        cwd=repo_root,
        check=False,
    )
    if quiet_result.returncode == 0:
        raise AutomessageError("no staged changes found.")
    if quiet_result.returncode not in {0, 1}:
        raise AutomessageError("failed to inspect staged changes.")

    diff_result = run_git(
        (
            "diff",
            "--cached",
            "--no-ext-diff",
            "--no-color",
            "--submodule=diff",
            "--binary",
        ),
        cwd=repo_root,
    )
    diff = diff_result.stdout.strip()
    if not diff:
        raise AutomessageError("staged diff was empty.")
    return diff


def run_git(
    args: tuple[str, ...],
    *,
    cwd: Path,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ("git", *args),
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        stderr = result.stderr.strip() or "git command failed."
        raise AutomessageError(stderr)
    return result


def normalize_message(raw: str, *, full: bool) -> str:
    message = raw.strip()
    if not message:
        raise AutomessageError("model returned an empty commit message.")
    if full:
        return message

    first_line = message.splitlines()[0].strip()
    first_line = first_line.lstrip("-* ").strip()
    if not first_line:
        raise AutomessageError("model returned an invalid single-line commit message.")
    return first_line


def is_valid_full_message(message: str) -> bool:
    parts = message.split("\n\n", maxsplit=1)
    if len(parts) != 2:
        return False
    subject, body = parts
    return bool(subject.strip()) and bool(body.strip()) and "\n" not in subject.strip()


def build_commit_command(message: str, *, full: bool) -> str:
    if full:
        delimiter = choose_heredoc_delimiter(message)
        return f"git commit -F - <<'{delimiter}'\n{message}\n{delimiter}"
    return f'git commit -m {shell_double_quote(message)}'


def choose_heredoc_delimiter(message: str) -> str:
    base = "AUTOMESSAGE_EOF"
    delimiter = base
    suffix = 1
    while delimiter in message:
        suffix += 1
        delimiter = f"{base}_{suffix}"
    return delimiter


def shell_double_quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("`", "\\`")
    )
    return f'"{escaped}"'


def copy_to_clipboard(text: str) -> None:
    backend = detect_clipboard_backend()
    if backend is None:
        raise AutomessageError(
            "no supported clipboard command found for --copy."
        )

    try:
        subprocess.run(
            backend.command,
            input=text,
            text=True,
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else backend.name
        raise AutomessageError(f"failed to copy to clipboard via {stderr}.") from exc


def detect_clipboard_backend() -> ClipboardBackend | None:
    candidates = (
        ClipboardBackend("pbcopy", ("pbcopy",)),
        ClipboardBackend("wl-copy", ("wl-copy",)),
        ClipboardBackend("xclip", ("xclip", "-selection", "clipboard")),
        ClipboardBackend("xsel", ("xsel", "--clipboard", "--input")),
        ClipboardBackend("clip", ("clip",)),
        ClipboardBackend(
            "powershell",
            ("powershell", "-NoProfile", "-Command", "Set-Clipboard"),
        ),
    )
    for candidate in candidates:
        if shutil.which(candidate.command[0]):
            return candidate
    return None


if __name__ == "__main__":
    raise SystemExit(main())
