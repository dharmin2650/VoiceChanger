# Reference voices

VoiceChanger converts to a target voice using a reference clip of
clear speech (at least 3 seconds; up to 2 minutes are kept — longer
is better, quality keeps improving up to ~5 minutes). The clip's
WavLM layer-6 features are computed once and cached as a feature
bank on disk; the bank is never recomputed per conversion.

**Consent rule:** reference voices must be used only with the speaker's
consent, never to impersonate someone.

## Female — the user's own clip (primary)

The user sends his own female voice clips (WhatsApp voice notes,
`.opus`, mono, 48 kHz — a 34.5 s clip and a 59.5 s clip, ~94 s total).
They are **not** in this repo — a real person's voice recordings stay
in the user's files. In the app: Voice setup → Female → "Pick a clip",
choose the `.opus` / `.m4a` / `.wav` file. The app decodes it to
16 kHz mono (Android MediaExtractor/MediaCodec handles Opus) and
builds the feature bank from it. To use both clips as one voice, pick
the longer one — or, for the best matches, a single longer recording
of the same voice.

## Female — built-in fallback (public domain)

Used only when no custom female reference is set.

- **Source:** *Pride and Prejudice* by Jane Austen, read by Karen
  Savage, Chapter 01 — LibriVox.
- **URL:**
  https://www.archive.org/download/pride_prejudice_krs_librivox/pride_and_prejudice_01_austen_64kb.mp3
- **License:** public domain. The LibriVox recording is dedicated to the
  public domain (the book itself is public domain; the LibriVox
  recording is released into the public domain — see
  https://librivox.app/book/1480 and
  https://archive.org/details/pride_prejudice_krs_librivox).
- **File:** 64 kbps MP3, 4:44. The app downloads it on demand, decodes
  it, and builds the feature bank once (capped at 2 minutes).

## Male — the user's own voice (primary)

Recorded in the app: Voice setup → Male → "Record my voice" (20
seconds of clear speech). The feature bank is built once and cached.

## Male — public-domain alternative (not wired in)

If a ready-made male voice is wanted, this LibriVox recording can be
picked in Voice setup → Male → "Pick a clip":

- **Source:** *The Green Odyssey* by Philip José Farmer, read by Mark
  Nelson, Chapters 01–03 — LibriVox.
- **URL:**
  https://archive.org/download/green_odyssey_librivox/the_green_odyssey_01-03_farmer_64kb.mp3
- **License:** public domain (LibriVox; see
  https://librivox.org/the-green-odyssey-by-philip-jose-farmer/ and
  https://archive.org/details/green_odyssey_librivox).
- **File:** 64 kbps MP3, 17.8 MB.
