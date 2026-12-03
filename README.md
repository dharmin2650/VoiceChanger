# VoiceChanger

An Android app that changes a recorded voice — men to women and women to
men — using on-device AI (kNN-VC). Step 1: record, convert, play, share.
Step 2 (later): live calls inside the app.

## What it does (Step 1)

1. Record your voice (16 kHz mono, up to 60 seconds).
2. Pick a target voice: **Female** or **Male**.
3. Convert the recording through kNN-VC — the words stay the same, the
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
  robotic/chipmunk because the voice shape stays male. kNN-VC rebuilds
  the whole voice in the target voice, so it sounds natural — but it is
  still a conversion, not the target person speaking.
- kNN-VC matches sounds, not words, so it works in Gujarati and Hindi
  as well as English — but a sound that never appears in the reference
  clip matches poorly. Longer references match better (up to ~5
  minutes). A short reference can make some words sound robotic; the
  fix is more reference audio of the target voice, not a setting.

## How it works

kNN-VC has no speech recogniser in it at all. A WavLM model turns
speech into sound features (layer 6, 50 frames per second). Each frame
of your recording is matched against the target voice's reference
features by cosine similarity (k = 4 nearest neighbours, averaged),
and a HiFi-GAN vocoder turns the matched features back into audio.
The target voice comes from a reference clip of clear speech: its
WavLM features are computed once and cached as a feature bank on disk
— never recomputed per conversion. The first version of this app used
MeanVC2 instead; its content path is an English/Chinese ASR encoder,
so Gujarati words forced through it came out robotic, and it was
replaced by kNN-VC in Dec 2026 after a PC listening test proved kNN-VC
on Gujarati (median pitch 106 -> 182 Hz, judged good by the user).

## Setup

- Android 8.0 (API 26) or later.
- On first run the app downloads the kNN-VC models from Hugging Face
  (~128 MB, **Wi-Fi only**), shows progress, and verifies every file's
  sha256 against the pinned manifest before keeping it. The HiFi-GAN
  vocoder is repaired at download time (the stock export has a 256x
  upsampling defect; the trained geometry is 320x — see
  `VocoderPatch.kt`), and the repaired file's sha256 is verified too.
  Phones that already downloaded the old MeanVC2 models (~461 MB) have
  those files deleted on first run — they are useless to kNN-VC — and
  reference voices must be set up once again (the old embeddings cannot
  be reused; pick the clip again in Voice setup).
- The models are cached in the app's private storage. Model binaries are
  never committed to this repo.

## Reference voices

- **Female:** pick your own clip in Voice setup (`.opus`, `.m4a` or
  `.wav` — a WhatsApp voice note works). Up to 2 minutes are used for
  the feature bank; longer is better. If you have not set one, a
  built-in public-domain LibriVox voice is available as a fallback (see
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

- **kNN-VC** (WavLM layer-6 features + kNN matching + prematched
  HiFi-GAN) — MIT. Source: https://github.com/bshall/knn-vc,
  ONNX export: https://huggingface.co/voiceclonnx/knn-vc
  (pinned revision `8a57475cf4cf6ef9322fab6efc6954daf3d6d9e7`).
- **WavLM** — MIT (Microsoft).
- **HiFi-GAN** — MIT.
- **ONNX Runtime** — MIT.
- Built-in female fallback voice: *Pride and Prejudice* by Jane Austen,
  read by Karen Savage (LibriVox, public domain) — see
  `REFERENCE_VOICES.md`.
