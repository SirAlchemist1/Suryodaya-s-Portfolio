# Launch films

The Danta Med, Parichaya AI and Ancoda Atlas launch films and their site previews are drawn
in code, after wellmade's `launch-videos` (motion graphics) and `product-motion-films` skills:
stepped UI at 15 pictures a second, smooth camera moves, hard cuts, scrambled type, stickers
that slam in, a big cursor with a dwell before each click, one music bed with a drop on the logo.

- `engine.py`: shared helpers. `danta.py`, `parichaya.py`, `atlas.py`: one film each (14 s, 1920x1080).
- `audio.py`: the synthesised score and UI sounds, mastered to -14 LUFS at encode time.
- Inputs: the real logos in public/logos, the Atlas flood-desk screenshot, and the sample ID
  cards cropped from the Parichaya KYC flow video (into /tmp/films/assets; see the scripts).

Render: `python3 danta.py <frames-dir>`, then encode with ffmpeg (see the commit that added this folder).
Needs cairocffi, opencv-python-headless, Pillow with raqm, and the Inter Tight, IBM Plex Mono and
IBM Plex Sans Devanagari fonts installed.
