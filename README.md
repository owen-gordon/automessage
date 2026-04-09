# automessage

`automessage` is a small Python CLI that reads the currently staged git diff, sends only that staged patch to the OpenAI API, and prints a commit message.

## Install

```bash
uv tool install --force .
```

The CLI uses `OPENAI_API_KEY` from the environment. During local development it will also load a nearby `.env` file if present.

## Usage

Generate a one-line commit message:

```bash
automessage
```

Generate a Conventional Commit instead of plain git style:

```bash
automessage --style conventional
```

Choose a different model:

```bash
automessage --model gpt-5.4-mini
```

Generate a full commit message with a body:

```bash
automessage --full
```

Copy a shell-ready commit command to the clipboard:

```bash
automessage --copy
automessage --full --copy
```

## Notes

- The tool only reads staged changes from `git diff --cached`.
- Unstaged and untracked files are not included in the prompt.
- `--style plain` is the default; `--style conventional` asks for a Conventional Commit prefix.
- `--copy` keeps stdout as the generated message and separately copies the command.
