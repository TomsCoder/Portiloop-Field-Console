# Package Guide

This package contains code shared by the runnable TMDA-PAV scripts. The
repository uses the hyphenated name `tmda-pav`, while Python imports use the
valid module name `tmda_pav`.

- Prefer explicit function arguments over reading another script's globals.
- Keep hardware access at the edges; waveform and scoring functions should be
  usable without opening an LSL or audio stream.
- Add a focused test whenever changing stimulus samples, sequence composition,
  response classification, or identifier validation.
- Import from the final module, such as
  `tmda_pav.audio.stimuli`, instead of copying a helper into an entry point.
