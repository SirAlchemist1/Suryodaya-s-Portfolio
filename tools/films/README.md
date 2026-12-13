# Launch films

The Danta Med, Parichaya AI and Ancoda Atlas launch films and their site previews are drawn
in code, after wellmade's `launch-videos` (motion graphics) and `product-motion-films` skills:
stepped UI at 15 pictures a second, smooth camera moves, hard cuts, scrambled type, stickers
that slam in, a big cursor with a dwell before each click, one music bed with a drop on the logo.

Each film uses a different wellmade template, and each opens on words that are written on:

- `danta2.py`: editorial manifesto. A proof page; a doctor's note writes on in handwriting behind a pen nib; captions type with a caret; a blue pen strikes "writing" and rings "listening". Quiet bed, pen and marker sounds.
- `parichaya2.py`: kinetic type. "Introducing" types on with a scrambled head; highlight bars grow with the words; UI chips sit inside the sentence; pixel-block wipes between scenes. Beat-driven score.
- `atlas2.py`: a drawn map film, no screenshots. Nepal as a dot field, with the border traced from the Survey Department's official political map of Nepal (including Lipulekh, Kalapani and Limpiyadhura) and georeferenced against Natural Earth (`nepal.json`, key `NepalOfficial`); the river drawn downstream from Rasuwa; a flood corridor that warms as the river reaches it; the desk's own headline; the same headline in six languages. Ambient score with water.

Shared: `engine.py` (stepped clock, stickers, cursor, images), `kit.py` (write-on, typing, pen marks, proof page, kinetic lines, pixel wipes), `audio2.py` (the three scores, mastered near -14 LUFS at encode).

Needs cairocffi, opencv-python-headless, matplotlib, Pillow with raqm, and these fonts installed: Inter Tight, IBM Plex Mono, IBM Plex Sans Devanagari, Newsreader, Kalam. River and district positions on the Atlas map are approximate.
