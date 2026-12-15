# Offline Voice Projects

Two tools on one shared offline speech pipeline (voice activity detection, faster-whisper on the GPU):

| Project | What it does |
|---|---|
| **dial** | Listens to audio (RTP, microphone, stream or files) for the spoken protocol below and sends UDP messages to the receiver set in `config/settings.yaml`. The call section itself is not touched. |
| **transcribe** | Transcribes audio files and live audio to text files: `<name>.txt` + `<name>.json` per audio file, `live_<time>.txt` + `.jsonl` per live session. |

Everything (hosts, ports, paths, model names, limits) is in `config/settings.yaml`. Nothing is hardcoded.

## The dial protocol

| Spoken | UDP message sent |
|---|---|
| `Dial 8783987359 Connect` | `018783987359` (opcode `01` + the number), as before. In addition `dial.digits` sends `018`, `017`, `018` ... one message per digit |
| `Dial 8783987359` (no Connect) | `018783987359`, sent after `number_timeout_seconds` (3 s) of silence. The digits do not wait for it |
| `Disconnect` | `02` (opcode `02`) |

- **Digits one by one (`dial.digits`, on by default).** A second thread sends every digit as its own UDP message (`dial.opcodes.digit` + the digit, shape in `dial.udp.digit_template`) or, for `./start.sh server`, its own response to the OC with a one-digit Dial Number. The whole number is still sent in the usual format; the digits are extra. The same digit twice (`5 5`) is sent twice. `Connect`, any other word and the silence timeout only end the digit stream; nothing waits for them. The whole number (and a hang-up) is always sent after the digits heard before it: it waits for the digit queue to empty, at most `dial.digits.max_wait_seconds` (1 s).
- **How a digit leaves before the phrase is finished (Whisper).** Whisper decodes a phrase only once it ends, so while you are still speaking the audio so far is decoded again every `dial.digits.interim_seconds` (0.4 s) on its own thread. A digit is sent when two decodes in a row agree on it, because Whisper often changes earlier words as more audio arrives and a sent digit cannot be taken back. The end-of-phrase result then sends only the digits not sent yet. Set `interim_seconds: 0` to turn the interim decoding off: the digits then go out one by one right after the phrase is decoded. The interim decodes share the one GPU model with the final decode, so a very small `interim_seconds` can delay the final result by one interim decode (`dial.live.min_silence_ms` and `asr.model_name` are the other levers for speed).
- The number may be spoken in several pieces ("Dial 87839" ... "87359 Connect"). It ends at `Connect`, at any other word, after the silence timeout, or after `send_after_digits` digits if you set that.
- `double nine`, `triple five`, `oh`/`zero` and numerals (`98765 43210`) are understood. Spoken tens ("ninety eight") are not.
- `Disconnect` also drops a number that was still being collected. The same number can be dialled again right after a disconnect; the same message twice within `dedupe_seconds` is sent once.
- Opcodes and message shapes are settings (`dial.opcodes`, `dial.udp.dial_template`, `dial.udp.disconnect_template`). Use `dial.udp.dry_run: true` to log messages instead of sending them.
- The words are settings too (`dial.words`). If Whisper writes your accent's "dial" differently, add that spelling there.

### Why it no longer dials things nobody said

Whisper invents sentences from silence and line noise ("Thanks for watching!", "Dial 9 3 7 5 ..."). Every step below removes some of that, and all of them are settings:

1. **Quiet sounds are never transcribed** (`live.min_loudness_db`, default -45 dBFS) and the voice activity detector needs two speech frames in a row (`live.vad.min_speech_frames`).
2. **Whisper is told not to improvise**: language fixed to English (`dial.language`; Indian English is English), no random re-sampling (`asr.temperature: [0.0]`), no prompt (a prompt gets repeated on silence).
3. **Phrases Whisper itself doubts are dropped** (`asr.filters.dial`: no-speech probability, confidence, repetition) and so are loops like "look look look look".
4. **Only the protocol counts**: other talk is ignored. A phrase with `dial` or `disconnect` is ignored if Whisper's confidence is below `dial.min_confidence` (0.5), and a number spoken faster than people can speak (`dial.max_digits_per_second`, 6) is treated as noise.
5. Numbers need `min_digits` to `max_digits` digits and can be forced to a pattern (`dial.number_pattern`, for example `^[0-9]{10}$`).

To see why something was ignored, set `logging.level: DEBUG`. `./start.sh server` always shows what was heard, the dialled number and the bytes sent, tagged `[OC <ip>]`:

```
[OC 172.210.120.248] START request  (command 01)
[OC 172.210.120.248] Heard: "Dial 12345 connect"  (confidence 0.93)
[OC 172.210.120.248] DIAL NUMBER 12345  (connect spoken)
[OC 172.210.120.248] SENT DIAL NUMBER 12345 -> 172.210.120.248:51435
[OC 172.210.120.248]      command=01  response_code=01  dial_number_length=05 (1 byte)  bytes=e2 dd 00 11 79 ...
[OC 172.210.120.248] STOP request  (command 02)
```

## OC interface: `./start.sh server`

Implements section 22 of the IRS (OC <-> AI module). Two UDP servers:

```
OC --OC_AI_MODULE_DIAL_REQUEST--> [control server, UDP server.control.port]
                                        |  opens (on the first start request)
                                        v
OC --voice (RTP)---------------> [voice server, UDP server.voice.port, multi-threaded]
                                        |  per OC: decode -> voice activity -> Whisper -> "Dial ... Connect" / "Disconnect"
OC <--AI_MODULE_OC_DIAL_RESPONSE-------+
```

### What the messages contain

| Field | `OC_AI_MODULE_DIAL_REQUEST` (id 120) | `AI_MODULE_OC_DIAL_RESPONSE` (id 121) |
|---|---|---|
| Source ID | the OC (221): stored by the AI module | 226 (the AI module) |
| Destination ID | 226 (the AI module); other values are ignored | the stored Source ID of the request (221) |
| Message Length | 2 bytes: the whole message | 2 bytes: calculated, the whole message |
| Message ID | 120 | 121 |
| OC IP address | the OC's own IP, 4 bytes | copied from the request, 4 bytes |
| Command | 1 = start, 2 = stop | ok = 1, not ok = 2 |
| Response Code | | ok = 1, not ok = 2 |
| Dial Number Length | | number of digits |
| Dial Number | | the dialled number (ASCII digits) |

Example, OC 10.0.0.5 asks to start (`dd e2 00 0a 78 0a 00 00 05 01`), and later the caller dials 8783987359 (`e2 dd 00 16 79 0a 00 00 05 01 01 0a 38 37 38 33 39 38 37 33 35 39`).

### What the AI module does

1. The **control server** is always listening. It checks the header, then the payload, and acts on the request's Command: `1` opens the voice server (if it is not open) and registers that OC, `2` ends its session (`server.control.request_actions`).
2. The **voice server** is multi-threaded: one thread receives every datagram and hands it to the session of its sender (matched by the OC's IP), and each OC session has its own audio thread and recognition thread. Up to `server.voice.max_sessions` OCs at once; the speech model is shared. Sessions end after `session_timeout_seconds` without audio; with `close_when_idle_seconds` the voice server itself closes when it has no sessions and reopens on the next request.
3. Answers to the OC, all in the response format:

| When | Command | Response Code | Number |
|---|---|---|---|
| a start or stop request worked (only if you set `ack_requests: true`; **off by default**) | 1 (ok) | 1 (ok) | none |
| someone says `Dial 8783987359 Connect` (Connect optional) | 1 (ok) | 1 (ok) | the number |
| someone says `Disconnect` | 1 (ok) | 1 (ok) | none |
| unknown Command, voice server full, nothing to stop | 2 (not ok) | 2 (not ok) | none |

**Normal call flow (shipped settings):** the OC sends one start request (repeats within `server.control.duplicate_request_seconds` are treated as retries and change nothing), the AI module answers nothing, the OC then sends the voice (RTP), and the AI module sends exactly one response per dialled number. The session stays open until the OC sends a stop request (`server.voice.session_timeout_seconds: 0`), because the OC asks only once and its voice may start much later. A response is never sent for an empty number. A spoken Disconnect is answered with ok / ok and no number unless `server.response.send_disconnect: false`.

A spoken Disconnect and a stop acknowledgement look the same (ok / ok / no number). If the OC must tell them apart, give a disconnect its own values: add `disconnect:` under `protocol.commands` and/or `protocol.response_codes` (the commented lines in the config), no code change needed.

### Where everything is set (`config/settings.yaml`, sections `protocol:` and `server:`)

Header and payload are parsed in two separate steps (`Protocol.parse_header`, then `Protocol.parse_payload`, which picks the layout from the message id), so either can change on its own. Without touching code you can change: field order, sizes and byte order (`protocol.header.fields`, `protocol.messages.*.fields`, `byte_order`); the message ids (`protocol.messages.dial_request.id` / `dial_response.id`); the CSCI ids (`protocol.ids`); the ok / not ok values (`protocol.commands`, `protocol.response_codes`); what Message Length counts (`length_counts`) and what happens on a wrong length (`on_length_mismatch`); the dial number encoding (`uint8` = one byte per digit holding its value 0-9, the default; `ascii` = the digit's character code; or `bcd`; counted in digits or bytes); where responses go (`server.response.destination`: the OC IP from the payload with `oc_port`, or the address the request came from); whether the response Destination ID is the request's Source ID (`destination_id_from_request`) or `protocol.ids.oc`; whether good requests are acknowledged (`ack_requests`). Fields are plain entries such as `{name: oc_ip, type: ip4}` or `{name: dial_number, type: digits, length_field: dial_number_length}`; the types are `uint`, `ip4`, `digits`, `bytes`, `text`. Keep the field names `oc_ip`, `command`, `response_code` and `dial_number` in the payloads and `source_id` / `destination_id` / `message_length` / `message_id` in the header (or set the role names under `protocol.header`).

Values still marked CONFIRM in the config are assumptions: the sizes of Source ID, Destination ID, Message ID and Dial Number Length (1 byte each, because the values fit), and the two UDP ports and the OC's response port. Open `server.control.port` and `server.voice.port` in the firewall.

## Why is the dial slow? The LATENCY timeline

Every time a number or a disconnect is sent, the log (console and `logs/voice.log`, with milliseconds) shows one block that
follows that command from the end of your speech to the message leaving:

```
12:04:31.482  INFO     [OC 10.0.0.5] LATENCY  DIAL 8783987359  (connect spoken)
    total 940 ms from the end of speech  (target 1000 ms: within target)
    stages (ms): silence-wait 320 | hand-over 0 | queue-wait 1 | model-wait 0 | prepare 38 | decode 570 | decide 1 | send 10
           0 ms  +      0  you stopped speaking (estimated)
         320 ms  +    320  silence confirmed, phrase closed (voice detector wait)
         ...
         940 ms  +     10  message sent on the network   <-- slowest is flagged on the line that took longest
```

| stage | what it is | what to change if it is the slow one |
|---|---|---|
| `silence-wait` | the voice detector waits for a short silence before it knows you finished | `dial.live.min_silence_ms` (lower = faster, but a long pause inside a number splits it into two phrases, which still works) |
| `queue-wait` | the phrase waited behind an earlier phrase | speech recognition is slower than speech: use a faster model |
| `model-wait` | another session was using the speech model | fewer parallel sessions, or a faster model |
| `prepare` / `decode` | Whisper itself | `asr.compute_type`, `asr.decode.dial.beam_size`, or a smaller model (`asr.model_name` and `asr.model_path`, for example `small.en` or `medium.en`; download it on the staging machine with `scripts/download_models.py`). `large-v3-turbo` only speeds up the decoder, not the encoder that large-v3 shares with it |
| `waited-for-connect` | "connect" was not heard, so the number waited for silence | check what Whisper heard (the `Heard:` line), or lower `dial.number_timeout_seconds` |
| `decide` / `send` | the dial protocol and the network send | normally 0-10 ms |

"you stopped speaking" is an estimate (the silence that confirmed the end is subtracted). The log also shows the time from the OC start
request to the first audio packet, and how long each recognition took (`Heard: ... recognised in ... ms`). At start-up the model is run
once on noise (`asr.warmup`); the log shows each warm-up run, and the last one is the normal speed of one phrase. Settings: `timing:` in
`config/settings.yaml` (`enabled`, `target_ms`).

## Layout

```
config/settings.yaml      all settings        config/bundle.conf   offline-bundle settings
voice/                    asr.py filters.py vad.py live.py rtp.py audio_sources.py files.py progress.py cli.py
voice/dial/               parser.py (words and digits)  session.py (the protocol)  sender.py (UDP)  service.py
voice/protocol/           codec.py (declarative field codec)  messages.py (header + payload, length rule)
voice/server/             control.py  voice_server.py  responder.py  app.py   (the OC interface)
voice/transcribe/         writer.py (txt/json/jsonl)     service.py
scripts/                  download_models.py build_bundle.sh install_offline.sh check_offline.py send_rtp.py
tests/                    no GPU or model needed (a few tests use the real voice activity model and a short speech sample)
start.sh                  launcher (activates venv, forces offline mode, finds pip CUDA libs)
```

## Quick start on a machine that has internet (testing / staging)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-gpu.txt
python scripts/download_models.py      # downloads the Whisper model into models/ (needs internet once)
python scripts/check_offline.py        # every line should say OK
./start.sh dial live
```

## Run

```bash
./start.sh dial file call.wav          # one file or a whole folder
./start.sh dial watch                  # new files in dial.input_dir
./start.sh dial live                   # RTP (default), microphone or stream, see live.source

./start.sh transcribe file talk.mp3
./start.sh transcribe watch            # transcribe.input_dir -> transcribe.output_dir
./start.sh transcribe live

./start.sh server                      # OC interface: control server + voice server (see below)
```

For `dial` set `dial.udp.host` / `dial.udp.port` first; `server` answers the OC in IRS format instead.

## Receiving audio over RTP / UDP

With `live.source: rtp` (the default) the program is the RTP/UDP server: it listens on a UDP port and treats the packets as live audio. Whisper does not listen to the network itself; this program receives, decodes and resamples the audio, then the normal live pipeline takes over.

| Setting | Meaning |
|---|---|
| `live.rtp.host` | address to listen on (`0.0.0.0` = all network interfaces) |
| `dial.rtp.port` / `transcribe.rtp.port` | UDP port each project listens on (5004 and 5006, so both can run at the same time) |
| `live.rtp.codecs` | RTP payload type to codec and sample rate: `0` = G.711 mu-law 8 kHz, `8` = G.711 A-law 8 kHz, `9` = G.722 (16 kHz audio), `97` = Opus (48000, 2 channels), `96` = 16-bit PCM (`l16`) at the rate you set. Opus and G.722 are decoded with the codec libraries inside PyAV |
| `live.rtp.mode` | `rtp` (RTP packets) or `raw` (bare PCM datagrams without RTP headers, format in `live.rtp.raw`) |

The sender must send RTP to this machine's address and that port, using a payload type listed in `live.rtp.codecs` (the usual telephone setting is payload type 0 or 8, 8 kHz). Open the UDP port in the firewall. Test senders:

```bash
python scripts/send_rtp.py call.wav --project dial          # this project's own test tool
ffmpeg -re -i call.wav -ac 1 -ar 8000 -c:a pcm_mulaw -f rtp rtp://<this-machine>:<port>
```

One sender at a time (a second sender is ignored until the first has been silent for `stream_switch_seconds`); late and duplicate packets are dropped and short losses are filled with silence; RTCP, DTMF and unknown payload types are ignored; when nothing arrives the program keeps feeding silence in real time so the last phrase is finished. Not supported: AMR, G.729.

## Microphone and live reliability

- The microphone is opened at the sound card's own sample rate and converted to 16 kHz here (many Linux sound cards cannot do 16 kHz directly), with PortAudio's `high` latency setting. If the computer is too busy and the microphone drops audio, a warning says so.
- Voice activity detection runs the Silero model that ships inside faster-whisper, on one CPU thread, about 0.2 ms per 32 ms of audio. No torch is needed any more, so it cannot compete with the speech model for CPU, and its state is reset after every phrase and after long silences so it cannot get stuck.
- If processing ever falls more than `live.max_lag_seconds` (1.5 s) behind real time, the old audio is skipped with a warning (a command heard late is worse than a command not heard). At most `live.max_pending_phrases` phrases wait for recognition; the oldest is dropped with a warning.
- The status line shows the level, `listening` / `speaking` / `transcribing`, the voice detector's probability (`vad 0.93`) and the lag (`lag 0.0s`). If you speak and `vad` stays low, the microphone level is too low or the wrong device is selected (`live.microphone_device`).

## Pulling a stream instead (RTSP, HTTP, HLS, UDP)

`live.source: stream` pulls a stream instead of waiting for RTP. It uses the FFmpeg libraries bundled inside the PyAV package (`live.stream_backend: pyav`), so no ffmpeg or GStreamer program has to be installed. Set `live.stream_url` and, if needed, `live.stream_options`, for example `{rtsp_transport: tcp}` for RTSP. For a live `udp://` stream add `stream_format: mpegts` and low-latency options such as `{probesize: "32768", analyzeduration: "500000", fflags: nobuffer}`. A lost stream is reopened every `stream_reconnect_seconds`; set it to 0 for files. `stream_backend: ffmpeg` still works if you prefer an external ffmpeg program.

## Build the offline bundle and install it (RHEL)

What was checked: every pinned package resolves to a prebuilt wheel for **Python 3.12 on RHEL 8 (glibc 2.28) and RHEL 9**, the install script works end to end from a wheelhouse with no network, and the tests pass on Python 3.10, 3.11 and 3.12. It has not been run on a real RHEL machine yet, so run `python scripts/check_offline.py` first.

1. **Python 3.12.** RHEL 8 and 9 offer it as a package (`dnf install python3.12 python3.12-pip`) and it is the default on RHEL 10. Do not use RHEL 9's default `python3` (3.9) or RHEL 8's (3.6): the pinned packages need 3.10 or newer. `config/bundle.conf` already sets `PYTHON_BIN=python3.12`.
2. **Build the bundle on any Linux x86_64 machine with internet** (it does not have to be RHEL): `./scripts/build_bundle.sh`. It downloads wheels for RHEL-compatible platforms (`TARGET_PLATFORMS`), the Whisper model and checksums. If the build machine is RHEL with `dnf`, it also downloads the RPMs listed in `RPM_PACKAGES` (Python 3.12) into the bundle. Without torch the bundle is small apart from the model and the CUDA libraries.
3. **Copy the project and `bundle/` to the target and run** `./scripts/install_offline.sh`. It verifies the checksums, installs the bundled RPMs if Python 3.12 is missing (needs root), creates `.venv` and installs from the wheelhouse.
4. **NVIDIA driver.** The driver is installed on the host, not through pip (the CUDA libraries come from the pip wheels). Install it from NVIDIA's RHEL repository for your RHEL release; for an offline machine, download the driver RPMs with `dnf download --resolve --alldeps` on a connected machine and carry them across.
5. **Firewall.** `sudo firewall-cmd --permanent --add-port=5004/udp --add-port=5006/udp && sudo firewall-cmd --reload` (use your own ports).
6. **Run as a service (optional).** Example `/etc/systemd/system/voice-dial.service`, with the project in `/opt/voice-projects`:

```ini
[Unit]
Description=Voice dial (RTP audio to UDP message)
After=network-online.target

[Service]
User=voice
WorkingDirectory=/opt/voice-projects
ExecStart=/opt/voice-projects/start.sh dial live
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Use `ExecStart=... transcribe live` for the transcription service. If SELinux is enforcing and the service fails with "Permission denied", look at `sudo ausearch -m avc -ts recent`; keeping the project under `/opt` instead of a home folder avoids the most common denial.

Microphone mode on RHEL needs the PortAudio system library (`portaudio`, from EPEL); RTP and stream modes do not. No ffmpeg or GStreamer is needed: audio files, RTSP/HTTP streams, Opus and G.722 are all handled by the FFmpeg libraries bundled in the PyAV wheel (they are not visible to RPM-based vulnerability scanners; update them by upgrading the `av` wheel).

## GPU, CPU and progress

- `asr.device: auto` uses a GPU when one is found and falls back to the CPU otherwise. `large-v3` is only practical on a GPU; on a CPU switch `asr.model_name` / `asr.model_path` to a smaller model such as `small.en` and rebuild the bundle.
- `asr.compute_type: int8_float16` keeps large-v3 within about half the GPU memory of float16. `asr.best_of: 1` stops Whisper from sampling 5 candidates when it retries a doubtful segment, a common cause of out-of-memory errors. If the GPU still runs out of memory the program continues by itself with the lower-memory steps in `asr.oom_fallback` (int8 with beam 1, then CPU), keeps the text already done and logs one warning. Check what else uses the GPU with `nvidia-smi`.
- Audio files of at least `progress.min_audio_seconds` (60 s) show one progress bar that stays on the last line; log messages print above it. Library chatter is hidden (`logging.library_level`).
- Language detection looks only at the start of a file. If your audio is English, set `transcribe.language: en` (the dial project already uses `dial.language: en`).

## Notes

- Live transcripts are written as `.txt` plus `.jsonl` (append-only, safe for long sessions). File transcripts get a full `.json`.
- Tested here: the protocol, filters, voice activity detection on a real recording (including 3 minutes of repeated phrases with line noise), RTP with G.711, G.722 and Opus from real ffmpeg senders, the microphone source with a stand-in sound card, the stream reader, the UDP messages and the installer. Not testable without your machine: Whisper itself and a real microphone, so run `python scripts/check_offline.py` and a sample call first.
