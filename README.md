# VoiceChanger

An Android app that changes a recorded voice — men to women and women to
men — using on-device AI (MeanVC2). Step 1: record, convert, play, share.
Step 2 (later): live calls inside the app.

## What it does (Step 1)

1. Record your voice (16 kHz mono, up to 60 seconds).
2. Pick a target voice: **Female** or **Male**.
3. Convert the recording through MeanVC2 — the words stay the same, the
   voice becomes the target voice.
4. Play the original and the converted recording, and share the
   converted WAV through the system share sheet.

## Honest limits

- **This app cannot change your voice on regular phone calls, and it
  cannot change your voice on WhatsApp calls.** Android sends the
  microphone straight to the network on a phone call, and WhatsApp
  captures the mic through its own encrypted pipeline — no app can
  intercept or inject audio into either one. Apps on the Play Store
  that claim to do this are faking it (they record and process files,
  or only work inside their own dialer).
- Step 1 works on **recordings only**. Step 2 will add live calls
  **inside this app** (both people use VoiceChanger), which is the only
  real way to change a voice during a call.
- Conversion is AI, not pitch-shifting: pitch-shift alone sounds
  robotic/chipmunk because the voice shape stays male. MeanVC2 rebuilds
  the whole voice in the target voice, so it sounds natural — but it is
  still a conversion, not the target person speaking.

## How it works

MeanVC2 splits what you say from how your voice sounds: an ASR encoder
turns your speech into content features, a diffusion model (DiT) rebuilds
those features in the target voice's style, and a Vocos vocoder turns
them back into audio. The target voice comes from a short reference clip
(3–20 seconds of clear speech): a speaker encoder turns the clip into a
256-dim embedding once, and that embedding is cached (~1 KB) — it is
never recomputed per conversion.

## Setup

- Android 8.0 (API 26) or later.
- On first run the app downloads the MeanVC2 models from Hugging Face
  (~461 MB, **Wi-Fi only**), shows progress, and verifies every file's
  sha256 against the pinned manifest before keeping it. Almost all of
  that is the 387 MB speaker encoder, which is only needed when setting
  up a reference voice.
- The models are cached in the app's private storage. Model binaries are
  never committed to this repo.

## Reference voices

- **Female:** pick your own clip in Voice setup (`.opus`, `.m4a` or
  `.wav` — a WhatsApp voice note works). The first ~15–20 seconds are
  used for the embedding. If you have not set one, a built-in
  public-domain LibriVox voice is available as a fallback (see
  `REFERENCE_VOICES.md`).
- **Male:** record your own voice in Voice setup (20 seconds), or pick a
  clip from the phone.
- **Consent:** reference voices must be used only with the speaker's
  consent, never to impersonate someone.

## Building

This repo builds with GitHub Actions (`.github/workflows/main.yml`):
push to `main` and download the `voicechanger-debug-apk` artifact.
Same pattern as the Aero repo (which builds green): Gradle 8.14.4 comes
from `gradle/actions/setup-gradle`, so the repo has no `gradlew` script
— locally, run `gradle wrapper` once to get `./gradlew` if you want it.

A local Gradle build is not possible in the sandbox this was written
in; the build is verified through Actions.

> Note: the GitHub App cannot push `.github/workflows/*` (403), so the
> workflow file must be created on the GitHub website. See the repo
> setup notes.

## Licenses and attributions

- **MeanVC2** (conversion graphs: fbank, asr, dit, vocos, gtm) —
  Apache-2.0. Source: https://github.com/ASLP-lab/MeanVC2,
  ONNX export: https://huggingface.co/kiarina/MeanVC2-ONNX
  (pinned commit `2db97430c6e315a819daa30e255e14615205a3d1`).
- **Speaker encoder** (WavLM-Large + ECAPA-TDNN) — CC BY-SA 3.0.
- **Vocos** vocoder — MIT.
- **WeNet** (the ASR encoder family) — Apache-2.0.
- **ONNX Runtime** — MIT.
- Built-in female fallback voice: *Pride and Prejudice* by Jane Austen,
  read by Karen Savage (LibriVox, public domain) — see
  `REFERENCE_VOICES.md`.
