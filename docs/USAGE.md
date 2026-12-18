# Using OpenValet: the details

The [README](../README.md) is the one-screen version, including the list of what Mac can do.
This page has the rest. One extra: you can talk to your Mac from your phone over LiveKit
(QR code, spoken PIN), see *Talk from Phone* in the menu bar.

The brain is **Claude** (the full Claude Code agent loop, through the Claude Agent SDK) with
your own login. Wake word (sherpa-onnx), speech recognition (Parakeet) and voice (Kokoro,
Kyutai Pocket TTS for cloning) run **locally and free**. Audio never leaves your Mac, unless
you turn on the optional phone feature, which relays audio through LiveKit.

## Connect Claude and Chrome

Mac uses **your** Claude and **your** Chrome. The Meet Mac window walks you through both and
shows live status; here is what happens underneath.

1. **Claude**, install [Claude Code](https://code.claude.com/docs/en/quickstart) and sign in
   (`claude`, then `/login`). Mac runs your `claude` with your claude.ai plan.
   An API key works too (`macctl secret set ANTHROPIC_API_KEY`, `auth = "api_key"`), but
   **Claude in Chrome only works with a claude.ai sign-in**, per Anthropic's docs.
2. **Chrome**, install the
   [Claude in Chrome extension](https://chromewebstore.google.com/detail/claude/fcoeoabgfenejglbffodgkkbkcdhcgfn)
   (v1.0.36+), sign it in to the same claude.ai account, then run `claude --chrome` once in a
   terminal: press Enter at the dialog, type `/chrome` and choose **Enabled by default**.
   That writes Claude's native-messaging host file and pairs the extension. Mac's
   *Check connection* button verifies all of it (Chrome running · extension · native host ·
   enabled · connected). Works with Chrome, Edge, Brave and Arc.

## Using it

| Say | Mac does |
|---|---|
| "Hey Mac, what's on my calendar tomorrow?" | answers by voice |
| "Hey Mac, find me 20 product managers in Bangalore on LinkedIn" | drives Chrome, narrates progress, reads the names, saves the list to `~/Documents/Mac/`, notifies you |
| "Hey Mac, draft an email to Sam about the demo" → "paste it in WhatsApp to Sam" → "looks good, send it" | multi-app flow; the send waits for your spoken **yes** |
| "Hey Mac, teach me system design interviews" | tutor mode: short spoken steps, drawn on the board as it goes |
| "Hey Mac, sketch how a load balancer works" | opens the board, draws it piece by piece and talks you through it |
| "stop" / "never mind" (while Mac is talking) | stops immediately |
| "stop everything" | ends the task, its background agents and the session at once; the next request starts fresh |
| "Hey Mac, go to sleep" | turns listening off (menu bar → Turn On to wake) |

After Mac answers, you have a few seconds to follow up **without** the wake word.
The app is `~/Applications/OpenValet.app`. Menu bar: Talk to Mac (⌥Space push-to-talk), Stop,
Turn Off/On, Mute, Board and Transcript, New Conversation, Talk from Phone…, Permissions…,
Launch at Login, logs, settings.

## The board and the transcript

Mac has a board it can draw and write on while it talks. Ask for anything that is easier to see
than to hear: "teach me how recursion works", "draw the water cycle", "compare renting and
buying side by side", "put the plan for the week on the board". A window opens beside what you
are doing, with the board on the left and a transcript on the right.

- Each piece appears as Mac starts talking about it, and a figure is built up in steps rather
  than shown all at once. While Mac is preparing a step the board says it is drawing.
- When it teaches, Mac works like a teacher at a whiteboard: it finds out where you are, takes
  one idea at a time, starts from an example, stops to ask you something, and ends with a short
  written recap. Answer, interrupt, or say "I know this part, skip it" at any time.
- The transcript shows what you said and what Mac said, each sentence as it is spoken. Select
  and copy text with ⌘A and ⌘C. It lives in the window only: it is not saved and not logged.
- The window never takes the keyboard from the app you are in. Close it and it stays closed for
  the rest of that answer; your next request can open it again. Menu bar → **Board and
  Transcript** opens it at any time, and Settings → Appearance → Board has a switch for the
  automatic opening.
- The board keeps what is on it while you stay on a topic. "Clear the board" wipes it, and so
  does New Conversation.

Not there yet: you cannot draw on the board yourself, a board cannot be saved or exported, and
it is shown only at the Mac (not on WhatsApp or when you talk from your phone). Formulas are
written as plain text. The board is an ordinary window, so it does not appear on top of an app
that is in full screen.

## Interrupting Mac

Talk over Mac while it speaks and it pauses once it has made out an interruption in what it
hears: "stop", "wait" or "hold on" at once, anything else after three words
(`listen.barge_in_min_words`), usually within a second of your first word. A cough, a door,
other noise, a "yeah" or "mm-hmm", and its own voice coming back through the microphone do not
pause it. A faint or distant sound (Mac's own speech leaking back, someone talking in another
room) is ignored whatever words speech recognition makes of it; only "stop" still counts.
`listen.barge_in_min_confidence` (0.95) sets how clearly it must register as a voice at the
microphone, and 0 switches that check off. If you speak softly or sit far from the microphone
and Mac ignores you when you talk over it, lower it (try 0.8). Set
`listen.barge_in_confirm = false` to pause on any sound of `listen.barge_in_onset_ms` (300 ms)
instead. Once you stop talking, what you said decides: silence, a backchannel, an echo of Mac's
own words or fewer than three words let it carry on; real words (and "wait" or "hold on",
however short) stop it for good. If Mac had finished thinking, your words become a new request;
if it was still working, they are passed to it as a steer. Either way Claude is told which part
of its answer you heard and which part you did not. "stop" always stops.

If you paused to think and carried on before the answer started playing, you were not
interrupting: what you said is the rest of your request ("book a meeting with Sam", "on Friday
at three"). Mac drops the answer it had begun and answers the whole request; you may hear the
first words of the first answer, then a short silence. This holds as long as Mac has not
started acting on the request (searching, opening something, asking you to confirm). After
that, and for anything you say once the answer is playing, your words reach Claude as a steer
or a new request, marked as said without the wake word, and whether they are meant for Mac is
its call.

If you start replying over Mac's last words and finish after it does, that is your follow-up,
with no wake word needed. A "yeah" or "okay" said along with Mac counts as a reply only when
Mac had just asked a question.

Talk over a confirmation question and Mac pauses it. A clear yes or no counts. A longer reply is
taken as a change: nothing is sent and Claude is told what you said. A short unclear sound lets
the question finish. A faint yes does not count; answer again once Mac has finished asking.

Barge-in needs the app's echo cancellation (the built-in audio path). `listen.barge_in = false`
restores the old rule: speech over Mac is dropped and only "stop" interrupts.

## End of turn

Mac does not end your turn on silence alone. After `listen.turn_check_ms` (300 ms) of quiet,
Pipecat Smart Turn v3.2 listens to the last few seconds and decides from the audio whether
the sentence is finished. A finished sentence ends the turn in about 360 ms; a trailing
"give me one fun fact about..." keeps it open until you go on, or until
`listen.turn_max_silence_ms` (2000) runs out. `listen.turn_threshold` (0.5) is the cut-off.
With `listen.smart_turn = false`, or when the model is missing, the old rule applies: the
turn ends after `listen.silence_ms` (700) of silence.

Command line (`macctl` is linked into `~/.local/bin`):

```
macctl status | ask "text" [--wait] | say "text" | stop | mute on|off | listen
macctl off | on | reset | remote-link | remote-end | logs | doctor [--deep] | models
macctl voice set sample.wav | voice reset | voice status   # voice cloning (Pocket TTS)
macctl secret set LIVEKIT_URL      # secrets live in the macOS Keychain
```

## Settings

Menu bar → **Settings…** (⌘,), also shown right after onboarding:

- **General**, Mac's name (the wake word follows it: "Hey Jarvis"), your name, the language Mac
  speaks (English US/UK, Spanish, French, Hindi, Italian, Japanese, Portuguese, Chinese, you
  still speak English for now), idle shutdown, follow-up window, launch at login.
- **Voice**, 54 built-in voices in 8 languages (US and UK English, Spanish, French, Hindi,
  Italian, Japanese, Portuguese, Mandarin) with ▶ preview, speed, and your cloned voice.
- **Appearance**, your picture (Mac's portrait), HUD position, whether the board opens by itself
  when Mac draws.
- **Permissions**, **Phone**, **Advanced** (Chrome, your own Claude MCP servers/skills, results
  folder, config and logs).

By voice: "Hey Mac, change your name to Jarvis", "use your default voice".
CLI: `macctl settings get`, `macctl settings set tts.voice=bm_george tts.speed=1.1`, `macctl voices`,
`macctl voice preview af_sky`.

## Authentication

- **Default (`auth = "claude_cli"`)**: Mac runs your installed `claude` with your own login.
  Anthropic's Agent SDK terms say third-party products may not *offer* claude.ai login to their
  users without approval, Mac is an open-source tool you install on your own machine with your
  own account; if you distribute a build to others, read those terms.
- **API key (`auth = "api_key"`)**: `macctl secret set ANTHROPIC_API_KEY`, then set
  `auth = "api_key"` under `[brain]` in `~/.mac-agent/config.toml`.

## Configuration

`~/.mac-agent/config.toml` (created with defaults on first run; `MAC_*` env vars override).
Notable keys: `wake.phrases` (default `["hey mac", "ok mac"]`), `brain.confirm_outward` (false: the model decides when to ask before sending, posting or paying; dangerous actions stay blocked), `brain.permission_mode` (`auto`: Claude Code's own classifier checks every tool call and anything it escalates is asked of you; `bypassPermissions` turns that off), the `listen.smart_turn` and
`listen.barge_in` settings above, `listen.followup_s`, `tts.voice`, `tts.engine` (`kokoro` | `clone`; the *Voice…* panel sets it), `brain.idle_shutdown_min`, `brain.setting_sources`
(`["user"]` loads your own `~/.claude` MCP servers, skills and plugins into Mac; `[]` isolates),
`results_dir` (`~/Documents/Mac`), `remote.enabled`.

That file covers voice. WhatsApp chats read their own copy of the `[brain]` keys from a
`[chat_brain]` section in `~/.mac-agent/agent/config.toml` (not created for you; anything missing
keeps its default). For example, to stop Mac asking for a yes before each send in chats:

```toml
[chat_brain]
confirm_outward = false
```

Restart the background services (`scripts/services.sh restart`) for it to apply. Scheduled runs
with nobody watching still never send or post by themselves.

## Screen off, screen locked

Mac keeps listening with the display off or the screen locked (it runs in your user session, not
on the lock screen). *Settings → General → Stay awake while listening* keeps the Mac from
sleeping while plugged in. While locked: voice, Chrome, shell, files and AppleScript automation
(Mail, Calendar, Notes, Messages) all work; clicking/typing inside apps and screenshots wait
until you unlock, Mac knows the difference and never tries to unlock. A closed MacBook lid still
sleeps the Mac unless an external display is attached.

Ask "what's on my screen?" or "what's this error?" and Mac looks at your screen (Screen
Recording permission).

## Memory

Mac keeps a small `~/.mac-agent/workspace/memory.md`, your name, how you like answers, your
projects, people you mention, recurring tasks, and updates it on its own from what *you* say
(never from web pages or documents it reads). Ask "what do you remember about me?" or say
"forget that". Before a conversation is retired, Mac writes a short "recent context" note so
"what were we doing?" works after a restart.

## Scheduled tasks and reminders

Tell Mac what to do and when, by voice or in a WhatsApp group:

- "Every weekday at 8, find 20 companies that fit my resume and save them to the sheet."
- "In two minutes, find three trending GitHub repos and put them in a note."
- "Remind me at 6 to call the bank."

Mac confirms the schedule in words and the background service runs the task at that time,
without you. Results go back where you asked: a task created in a WhatsApp group posts its
report in that group; a task created by voice shows a Mac notification (allow notifications
for OpenValet in System Settings), and "what did the 8 am task find?" reads the full report.
Reminders deliver your words at the time, with no Claude run.

Rules worth knowing:

- Runs are unattended. Nothing that sends, posts, pays or deletes happens without you: such a
  step is skipped and listed in the report as waiting for your OK, and "go ahead" later
  finishes it in a normal conversation.
- Each task keeps its own memory between runs. A task created in a group shares it with what
  you tell Mac in that group, so "skip fintech from now on" sticks. One group holds one task;
  ask in another group for a second one.
- A run never interrupts you: it waits until your conversation in that group is over, and a
  message from you during a run steers the run.
- If the Claude usage limit stops a run, you get one message with the reset time. Reply
  "continue <task name>" to pick up where it left off, or "stop <task name>".
- Settings > Tasks shows every task with its schedule, next and last run and history, and lets
  you run, pause, edit, continue, stop or delete it. "What tasks do I have?" and "pause the
  8 am one" work too.
- A task can run on its own model and effort: pick them in the task's editor in Settings >
  Tasks, or say "run the job scan on Opus at high effort". Model is Sonnet, Opus, Haiku or a
  full model id; effort is low, medium, high, xhigh or max. Left alone, a task uses your
  default model and Claude Code's default effort. A change applies from the next run.
- A run keeps the Mac awake while it is plugged in. On battery a sleeping Mac is left asleep:
  the run starts or carries on when the Mac wakes (up to six hours late, then it is skipped).

Tasks live in `~/.mac-agent/agent/state/tasks.json`, with each task's run history and notes
under `~/.mac-agent/agent/tasks/`.

## The background services (WhatsApp)

The WhatsApp bot (chatd) and the agent behind it (agentd) can run in the background on their own.
They start when you log in, restart by themselves if they crash, and need no open terminal.

```bash
scripts/services.sh install     # start now and at every login
scripts/services.sh status      # what is running, from which commit, and whether WhatsApp is connected
scripts/services.sh update      # switch to the commit you have checked out and restart
scripts/services.sh rollback    # go back to the commit that ran before
scripts/services.sh restart     # restart both (also brings back a bot that stopped)
scripts/services.sh uninstall   # stop and remove
```

The service runs a frozen copy of the last commit, kept in `~/.mac-agent/release/`, never the
files you are editing. Changes reach it only when you commit and run `update`. `install` and
`update` refuse to run while the repo has uncommitted changes unless you add `--allow-dirty`
(the last commit is still what runs). The last 3 copies are kept for `rollback`. The WhatsApp
bridge is built from that copy when Go is installed; without Go, the prebuilt bridge for the
snapshot's `VERSION` is downloaded from the GitHub release. After a dependency change, run
`install.sh` before `update`.

If the bot stops for a reason a restart can't fix (its settings are wrong, its message budget is
spent, or WhatsApp is in use by another run), it stays stopped and `status` says why. The agent
keeps running. Fix the cause, then run `restart`. Logs are in `~/Library/Logs/Mac/services.log`.
They never contain message text.

macOS may ask once whether Python may use files in the folder that holds this repo (for example
Desktop or Documents). Allow it, or keep the repo outside those folders.

## How it works

Short version:

```
OpenValet.app (Swift)  ── mic w/ echo cancellation ──►  macd (Python)
   menu bar, HUD, permissions,                        wake word → VAD → STT → Smart Turn → orchestrator
   supervises the daemon                          → Claude (Agent SDK, --chrome) → TTS
                 ◄── speech audio ────────────────  safety hook gates outward actions
```

Everything irreversible goes through a `PreToolUse` hook that classifies each tool call
(shell commands are parsed, script files are read, the frontmost app and current browser tab
are checked). An outward action is refused until the orchestrator has heard you say "yes" to a
spoken summary; the resulting token is bound to that one action and expires in 120 s.
The model can only ask: the token is minted when you say yes, bound to that tool and
destination, and the model never sees it, so prompt injection from a web page cannot mint one.

## Development

```bash
make app          # build + sign build/OpenValet.app
make test         # Swift + Python tests
cd daemon && uv run pytest -q -m "not live and not models and not perf"   # fast unit suite
cd daemon && uv run pytest -q -s -m perf                       # benchmarks, run alone (W6 latency gate)
cd daemon && uv run pytest -q -m models                       # needs downloaded models
cd daemon && uv run pytest -q -m live                         # needs claude login / LiveKit creds
uv run macd --audio sounddevice   # headless daemon (permissions attribute to your terminal)
```


## The mac command

`scripts/mac` links WhatsApp and manages the groups Mac answers in. Group names match
WhatsApp's, ignoring case and extra spaces.

```
scripts/mac whatsapp link                      show a QR code, link, pick groups
scripts/mac chats [list]                       the groups Mac has settings for
scripts/mac chats add "<group>"                answer in a group
scripts/mac chats on|off "<group>"             turn a group on or off
scripts/mac chats allow|deny "<group>" <what>  for example: deny "Family" Chrome, the web
scripts/mac chats remove "<group>"             forget a group's settings
scripts/mac status                             same as scripts/services.sh status
```

What a group may use: reading files, writing files, Chrome, the web, the desktop, sending
files, sending messages for you, reading group messages. New groups start with everything on.

`link` stops the background services while it runs, because WhatsApp's data allows one user at
a time, and starts them again afterwards. It saves your chat list to
`~/.mac-agent/chat/pairing.json`. Never-listed chats (`never_chats` in
`~/.mac-agent/chat/config.toml`) are kept there so they stay blocked, but they are never
offered. The `chats` commands need the services running (`scripts/services.sh install`); they
talk to Mac's agent with a token the services make at each start
(`~/.mac-agent/run/app-token`, readable only by you).

## WhatsApp

Mac links to your own WhatsApp as a linked device, like WhatsApp Web.

```bash
cd ~/OpenValet
scripts/mac whatsapp link          # scan the QR code with your phone, then pick groups
scripts/services.sh install        # run it in the background, at every login
scripts/mac chats add "Family"     # add another group later
```

In a group, only your own messages that start with "Mac" are requests ("Mac, find me 20 jobs").
"Mac, stop" stops the current task; "Mac, stop everything" also ends background work and starts a
fresh session.
Reply to any of Mac's messages and the prefix is not needed. It reads the group's last 50
messages (8,000 characters at most) so it can follow the conversation; those go to Claude as
context and are never treated as instructions. Each group has its own persona and permissions
(`scripts/mac chats deny "Family" Chrome, the web`, `chats off`, `chats remove`), and a
never-list of chats Mac will never read or write (`never_chats` in the chat config). Plain text
only: no polls, no buttons.

## Safety in detail

- Irreversible actions wait for your yes to a summary of that exact action. The model can only
  ask. The token is minted when you say yes to the summary, is bound to that tool and
  destination, and the model never sees it. Prefer the model's own judgement? Set
  `confirm_outward = false` under `[brain]`: it then asks only when it thinks it should (once per
  batch), and the hook blocks only dangerous actions. WhatsApp chats have their own copy of this
  setting, see [Configuration](#configuration).
- Secrets are never readable: `~/.ssh`, keychains, browser profiles, `~/.aws` and similar.
  Tools can write only Mac's own workspace and memory under `~/.mac-agent`; settings, tokens
  and the WhatsApp link are never readable or writable.
- In WhatsApp, only your own messages are requests. Everyone else's are context.
- The gate is a rule-based filter, not a sandbox. Add only groups whose members you trust, and
  deny writing files where you do not need it.

## Updates

```bash
cd ~/OpenValet
git pull && ./install.sh           # the app and the Python environment (the one-liner also pulls)
scripts/services.sh update         # the background WhatsApp services
scripts/services.sh rollback       # back to the commit that ran before
scripts/mac status                 # what is running, and whether WhatsApp is connected
```

The services run a frozen copy of a commit, so editing the repo never changes what runs.
A restart during a task is not a loss: the request is picked up again in the same session, with
a note to Claude to continue rather than start over.

## Your data

Everything lives on your Mac, never in git: settings, memory and the WhatsApp link in
`~/.mac-agent/`, secrets in the Keychain, logs in `~/Library/Logs/Mac/` (no message text).
Audio never leaves your Mac, unless you turn on the optional phone feature, which relays audio
through LiveKit. Your requests and what Mac reads for them go to Anthropic as part of your
Claude session.

Mac runs your installed `claude` with your own login. Anthropic's Agent SDK terms say
third-party products may not offer claude.ai login to their users without approval; Mac is an
open-source tool you install on your own machine with your own account, and if you distribute
a build to others, read those terms. An API key works too (`auth = "api_key"`, see
[Authentication](#authentication)).

## Uninstall

```bash
cd ~/OpenValet
scripts/services.sh uninstall      # stop the background services
./install.sh --uninstall           # remove the app, settings and (if you say so) data
```

Then delete `~/OpenValet`. To unlink WhatsApp, remove this Mac under Settings, Linked devices in WhatsApp on your phone.

## License

MIT, see [LICENSE](../LICENSE). Speech models carry their own licenses (sherpa-onnx: Apache-2.0;
Parakeet: CC-BY-4.0; Kokoro: Apache-2.0; Silero VAD: MIT; Pipecat Smart Turn v3.2: BSD-2-Clause; Kyutai Pocket TTS weights: CC-BY-4.0;
only clone voices you own or have permission to use).
