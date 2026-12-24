# OpenValet

**Talk to your Mac. It does the work, in your apps, and asks before anything leaves the machine.**

Say *"Hey Mac, find three trending repos, put them in a note and send the list to my team on
WhatsApp"* and it does it, across apps, while you sit back, and it asks before the send. The brain is Claude (the full Claude
Code agent loop through the Claude Agent SDK) with your own Claude login; the wake word, speech
recognition, end-of-turn detection and voice run locally on your Mac. It also answers in the
WhatsApp groups you add, and a deterministic safety gate blocks anything irreversible until you
say yes.

The project is OpenValet; the assistant answers to Mac.

https://github.com/user-attachments/assets/9546e775-8517-4e08-9856-7d4046ce1c8d

*Demo 1, sound on: ask Mac how a request reaches a server, and it draws on a board while it explains. Interrupt whenever you like.*

https://github.com/user-attachments/assets/c1c7072c-8d54-498f-97c7-fa164fd34aa8

*Demo 2, sound on: a projector controlled by voice, through the [connectors](https://github.com/SamarthY06/connectors) hub.*

## Quickstart

You need an Apple Silicon Mac on macOS 14 or newer, [Claude Code](https://code.claude.com/docs/en/quickstart)
installed and signed in (`claude`, then `/login`), and the Xcode Command Line Tools
(`xcode-select --install`).

```bash
curl -fsSL https://raw.githubusercontent.com/SamarthY06/OpenValet/main/install.sh | bash
```

This clones the repo into `~/OpenValet`, installs [uv](https://docs.astral.sh/uv/) if needed, sets
up Python (about 600 MB), downloads the speech models (about 1 GB on disk), builds `OpenValet.app`
and opens it. If Claude Code is missing, the installer offers to install it and sign you in. The
**Meet Mac** window walks you through the permissions and Chrome pairing.

Then say: **"Hey Mac, what can you do?"**

Flags pass through as `| bash -s -- --yes --no-open`. If you would rather look first:
`git clone https://github.com/SamarthY06/OpenValet.git ~/OpenValet && cd ~/OpenValet && ./install.sh`.

## What it can do

- **Works across your apps**: Chrome (your own logged-in browser), Mail, WhatsApp, Notes, Calendar, Reminders, Finder, Terminal.
- **Holds a conversation**: talk over Mac and it pauses at once; it knows which part of its answer you heard.
- **Works while you are away**: "every weekday at 8, find 20 companies that fit my resume" runs on its own and reports back.
- **Sees your screen**: "what's this error?" and it looks.
- **Draws while it explains**: "teach me consistent hashing" opens a board and a transcript.
- **Controls your devices**: projectors, TVs and phones through the [connectors](https://github.com/SamarthY06/connectors) hub.
- **Answers in WhatsApp**: in the groups you add, only to your own messages. [Setup](docs/USAGE.md#whatsapp).
- **Remembers you**: your name, preferences and projects, in a plain `memory.md` you can read.
- **Talks like a person**: 54 voices in 8 languages, or clone your own voice locally.
- **Light**: idles at about 1 % CPU; a real Off switch releases the microphone.

## Try saying

| Say | Mac does |
|---|---|
| "Hey Mac, what's on my calendar tomorrow?" | answers by voice |
| "Hey Mac, find 20 product managers in Bangalore on LinkedIn" | drives your Chrome, saves the list to `~/Documents/Mac/` |
| "Hey Mac, draft an email to Sam", then "send it" | the send waits for your spoken **yes** |
| "...and make it two sentences" (over Mac's voice) | pauses, drops the rest of its answer, takes the new request |
| "stop" | stops at once |

Menu bar: push-to-talk (⌥Space), Stop, Turn Off, Settings. Command line: `macctl`.

## Safety

- Anything irreversible (send, post, pay, delete, upload) is blocked by a hook until you say "yes" to a spoken summary of that exact action.
- Secrets are never readable: `~/.ssh`, keychains, browser profiles, `~/.aws` and similar.
- In WhatsApp, only your own messages are requests. Everyone else's are context.
- The gate is a rule-based filter, not a sandbox. Details and settings: [Configuration](docs/USAGE.md#configuration).

## Your data

Everything lives on your Mac, never in git. Audio never leaves your Mac unless you turn on the optional phone feature. Your requests and what Mac reads for them go to Anthropic as part of your own Claude session. [More](docs/USAGE.md#your-data).

## More

- [docs/USAGE.md](docs/USAGE.md): every command and setting, WhatsApp, updates, uninstall, your data, development.
- [docs/FAQ.md](docs/FAQ.md): Intel Macs, Windows, Linux, older macOS, API keys, where audio goes.
- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md)

License: MIT ([LICENSE](LICENSE)). The speech models carry their own licenses: sherpa-onnx
Apache-2.0, Parakeet CC-BY-4.0, Kokoro Apache-2.0, Silero VAD MIT, Pipecat Smart Turn v3.2
BSD-2-Clause, Kyutai Pocket TTS weights CC-BY-4.0.
