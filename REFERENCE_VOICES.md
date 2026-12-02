# Reference voices

VoiceChanger converts to a target voice using a short reference clip
(3–20 seconds of clear speech). A speaker encoder turns the clip into a
256-dim embedding once; the embedding (~1 KB) is cached and the encoder
is never re-run per conversion.

**Consent rule:** reference voices must be used only with the speaker's
consent, never to impersonate someone.

## Female — the user's own clip (primary)

The user sends his own female voice clip (a WhatsApp voice note,
`.opus`, mono, 48 kHz, ~34 seconds). It is **not** in this repo — a real
person's voice recording stays in the user's files. In the app: Voice
setup → Female → "Pick a clip", choose the `.opus` / `.m4a` / `.wav`
file. The app decodes it to 16 kHz mono (Android
MediaExtractor/MediaCodec handles Opus) and uses the first ~15–20
seconds for the embedding.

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
  it, and computes the embedding once.

## Male — the user's own voice (primary)

Recorded in the app: Voice setup → Male → "Record my voice" (20
seconds of clear speech). The embedding is computed once and cached.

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
