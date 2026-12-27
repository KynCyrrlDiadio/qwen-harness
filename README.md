# qwen harness

A local coding agent: one Python file, standard library only, no internet needed.

- **Model** runs on the host in Ollama, on its GPU(s): `qwen3.8:27b`, 64k context.
- **Tools** (read, write, edit, grep, glob, shell, plan, memory, skills) run inside the test VM only.
- The VM reaches the model at `http://192.168.122.1:11434` over the libvirt NAT bridge
  (libvirt's default address; change it with `QWEN_HOST` if yours differs).

## Use

    # on the host, if the model server is not running:
    systemctl start ollama

    ssh -i ~/.ssh/<vm-key> <user>@<test-vm-ip>
    cd ~/<project-directory>
    qwen                      # interactive
    qwen -p "run the tests and fix what fails"    # one task, then exit
    qwen -c                   # continue the last session in this directory
    qwen --ask                # confirm every write and shell command
    qwen --check              # is the model server reachable?

Inside a session: `/help`, `/undo`, `/diff`, `/status`, `/model`, `/think on|off`, `/skills`,
`/mode auto|ask`, `/compact`, `/clear`, `/exit`. `/model <name>` switches model without
leaving the session.

## Stopping a turn (Ctrl-C)

Ctrl-C stops what the model is doing and returns to the `>` prompt. The session stays open.

- The request to the model server is closed, so the server stops generating.
- A shell command the model started is killed (with everything it launched).
- What the model had written so far, and the output of the stopped command, stay in the
  conversation: type `continue`, or give a different instruction.
- `/undo` still reverts the file changes of the stopped turn.
- Pressing Ctrl-C several times is safe. Only at an empty prompt does a second Ctrl-C
  within 2 seconds quit (Ctrl-D and `/exit` also quit).

Ctrl-Z does not stop a turn: it suspends the whole program, which then ignores a plain
`kill` until resumed. Bring it back with `fg`. A plain `kill <pid>` of a running session
exits cleanly and leaves a session `qwen -c` can continue.

## Memory between sessions

Each project has a notes file that outlives the session. The model writes to it with two
tools, `remember` (add one short note) and `forget` (delete notes containing some text),
and every new session in that project starts with the notes in front of the model.

- Say "remember that ..." and it is saved. The model is also told to save decisions,
  preferences, how the project is built and tested, and what is left at the end of a
  piece of work; how often it does that unprompted depends on the model.
- `/memory` shows the notes and the file's path, `/remember TEXT` adds one yourself,
  `/forget TEXT` deletes every note containing TEXT. The file is plain text; edit it freely.
- The file lives in the VM at `~/.qwen-harness/memory/<project path>.md`, outside the
  project, so notes are never committed or published with the code.
- Each note can be up to 2,000 characters; the newest ~24,000 characters are loaded
  (override with `QWEN_NOTE_CHARS` / `QWEN_MEMORY_CHARS`). `/undo` does not revert notes.
- This is different from `qwen -c`, which reloads the whole last conversation. Notes are
  loaded by every session, including a plain `qwen`.

## Skills

A skill is a folder with a `SKILL.md`: a short header (`name`, `description`, optionally
`disable-model-invocation: true`) and step-by-step instructions for one kind of work. It is
the same format Claude Code and Codex use, so skill repositories can be copied in unchanged.

- **Where:** any `SKILL.md` below `~/.qwen-harness/skills/` in the VM (every project), and in a
  project's own `.qwen/skills/`, `.agents/skills/` or `.claude/skills/`. A project skill with
  the same name wins.
- **The model** sees one line per skill in its starting prompt (name + description, ~850
  tokens for the 27 installed) and loads the full instructions with its `skill` tool when a
  task matches. Skills marked `disable-model-invocation: true` are yours only: the model is
  told they exist but cannot load them.
- **You** start any skill by typing `/name` plus what to apply it to, e.g.
  `/diagnosing-bugs the export test fails on empty input` or `/grill-with-docs`. It also works
  one-shot: `qwen -p "/tdd add a date parser"`. `/skills` lists them (and picks up newly
  copied folders without restarting).
- **Installed:** Matt Pocock's skills (github.com/mattpocock/skills, MIT), the `engineering/`
  and `productivity/` folders, in `~/.qwen-harness/skills/mattpocock/`. Update by copying a
  newer checkout over them.
- **Limits:** these skills were written for Claude Code / Codex. Where one asks for
  sub-agents (e.g. `code-review` runs two reviews in parallel), a question dialog or an issue
  tracker, Qwen is told to do the nearest thing itself or say what is missing. Several engineering
  skills expect `/setup-matt-pocock-skills` to have been run once in the repo first. A loaded
  skill is part of the conversation, so `/compact` can summarize it away; load it again if needed.

## Using a llama.cpp model instead of Ollama

The harness also talks to llama.cpp's own server (`llama-server`), which serves one GGUF
file directly. On the host:

    # free the GPUs first if Ollama has a model loaded
    OLLAMA_HOST=192.168.122.1:11434 ollama ps        # then: ollama stop <name>

    llama-server -m /path/to/model.gguf \
        --host 192.168.122.1 --port 8080 \
        --jinja -c 65536 -ngl 99

- `--host 192.168.122.1` makes it reachable from the VM (the default 127.0.0.1 is not).
- `--jinja` turns on the model's chat template, which tool calling needs.
- `-c` is the context size and `-ngl 99` puts every layer on the GPUs. Both are fixed for
  as long as that server runs; the harness reads the context size from the server.
- One time only, open the port to the VM:
  `sudo firewall-cmd --zone=libvirt --add-port=8080/tcp --permanent && sudo firewall-cmd --reload`

Then in the VM:

    qwen --host http://192.168.122.1:8080 --check
    qwen --host http://192.168.122.1:8080

The server type is detected automatically; `--api openai` forces it (needed for other
OpenAI-style servers, which do not answer llama-server's `/props`). To make it the
default, put `{"host": "http://192.168.122.1:8080"}` in `~/.qwen-harness/config.json`
or set `QWEN_HOST`. `QWEN_API_KEY` is sent as a bearer token if the server wants one.
Ctrl-C, `/undo`, `/diff` and the rest work the same. `/model` cannot switch models on
this kind of server: it serves the file it was started with.

## Rolling back

1. **One turn:** `/undo` restores every file to how it was before the last turn (git
   repositories only; snapshots are hidden commits under `refs/qwen/checkpoints/`,
   your branch, index and stash are untouched).
2. **Whole VM:** from the host,
   `virsh -c qemu:///system snapshot-revert <test-vm> <snapshot-name>`
   returns the VM to the state before the harness was installed (this also removes the
   harness from the VM; reinstall from this directory).

## Settings

`~/.qwen-harness/config.json` in the VM, or environment variables `QWEN_HOST`,
`QWEN_MODEL`, `QWEN_NUM_CTX`, `QWEN_THINK`. A `QWEN.md` (or `AGENTS.md` / `CLAUDE.md`)
in the project root is loaded as project instructions.

## Reinstall into the VM

    scp -i ~/.ssh/<vm-key> qwen.py <user>@<test-vm-ip>:qwen-harness/qwen.py
