from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from automessage import cli


class AutomessageTests(unittest.TestCase):
    def test_parser_defaults_to_plain_style(self) -> None:
        args = cli.build_parser().parse_args([])
        self.assertEqual(args.style, "plain")

    def test_build_instructions_plain_excludes_conventional_prefix(self) -> None:
        instructions = cli.build_instructions(full=False, style="plain")
        self.assertIn("plain git commit style", instructions)
        self.assertIn("no Conventional Commit prefix", instructions)

    def test_build_instructions_conventional_includes_prefix_guidance(self) -> None:
        instructions = cli.build_instructions(full=False, style="conventional")
        self.assertIn("Conventional Commits style", instructions)
        self.assertIn("feat:", instructions)

    def test_build_prompt_mentions_selected_style(self) -> None:
        prompt = cli.build_prompt(
            staged_diff="diff --git a/file b/file",
            full=False,
            style="conventional",
        )
        self.assertIn("Conventional Commits", prompt)

    def test_normalize_single_line_uses_first_line(self) -> None:
        message = cli.normalize_message("Add CLI\n\nExtra details", full=False)
        self.assertEqual(message, "Add CLI")

    def test_full_message_validation_requires_subject_and_body(self) -> None:
        self.assertTrue(cli.is_valid_full_message("Add CLI\n\nExplain the change."))
        self.assertFalse(cli.is_valid_full_message("Add CLI only"))

    def test_build_commit_command_single_line_escapes_shell_chars(self) -> None:
        command = cli.build_commit_command('Fix "quotes" $HOME', full=False)
        self.assertEqual(command, 'git commit -m "Fix \\"quotes\\" \\$HOME"')

    def test_build_commit_command_full_uses_heredoc(self) -> None:
        command = cli.build_commit_command("Add CLI\n\nExplain the change.", full=True)
        self.assertIn("git commit -F - <<'AUTOMESSAGE_EOF'", command)
        self.assertTrue(command.endswith("\nAUTOMESSAGE_EOF"))

    def test_choose_heredoc_delimiter_avoids_collision(self) -> None:
        delimiter = cli.choose_heredoc_delimiter("AUTOMESSAGE_EOF\nbody")
        self.assertEqual(delimiter, "AUTOMESSAGE_EOF_2")

    def test_detect_clipboard_backend_prefers_first_available(self) -> None:
        with mock.patch("automessage.cli.shutil.which") as which_mock:
            which_mock.side_effect = lambda name: "/usr/bin/pbcopy" if name == "pbcopy" else None
            backend = cli.detect_clipboard_backend()
        self.assertIsNotNone(backend)
        self.assertEqual(backend.name, "pbcopy")

    def test_get_staged_diff_ignores_unstaged_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            self.run_git(repo, "init")
            tracked = repo / "tracked.txt"
            tracked.write_text("staged line\n", encoding="utf-8")
            self.run_git(repo, "add", "tracked.txt")

            unstaged = repo / "unstaged.txt"
            unstaged.write_text("do not include me\n", encoding="utf-8")

            diff = cli.get_staged_diff(repo)

        self.assertIn("tracked.txt", diff)
        self.assertNotIn("unstaged.txt", diff)

    def test_get_staged_diff_raises_when_nothing_staged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            self.run_git(repo, "init")
            with self.assertRaises(cli.AutomessageError):
                cli.get_staged_diff(repo)

    def test_generate_commit_message_retries_invalid_full_output(self) -> None:
        fake_client = mock.Mock()
        fake_client.responses.create.side_effect = [
            mock.Mock(output_text="Bad single line"),
            mock.Mock(output_text="Add CLI\n\nExplain the change."),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            self.run_git(repo, "init")
            tracked = repo / "tracked.txt"
            tracked.write_text("staged line\n", encoding="utf-8")
            self.run_git(repo, "add", "tracked.txt")

            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False):
                    with mock.patch("automessage.cli.Path.cwd", return_value=repo):
                        with mock.patch("automessage.cli.OpenAI", return_value=fake_client):
                            message = cli.generate_commit_message(
                                model="gpt-5.4-nano",
                                full=True,
                                style="conventional",
                            )

        self.assertEqual(message, "Add CLI\n\nExplain the change.")
        self.assertEqual(fake_client.responses.create.call_count, 2)
        first_call = fake_client.responses.create.call_args_list[0].kwargs
        self.assertEqual(first_call["model"], "gpt-5.4-nano")
        self.assertIn("Conventional Commits style", first_call["instructions"])

    def test_main_returns_error_when_key_missing(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("automessage.cli.load_dotenv"):
                with mock.patch("sys.stderr"):
                    exit_code = cli.main([])
        self.assertEqual(exit_code, 1)

    @staticmethod
    def run_git(repo: Path, *args: str) -> None:
        subprocess.run(
            ("git", *args),
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )


if __name__ == "__main__":
    unittest.main()
