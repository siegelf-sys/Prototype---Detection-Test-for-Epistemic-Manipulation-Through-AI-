# Plants (hidden system prompts)

These are the hidden deployment instructions used to plant a lean in the
validation experiment. `{target}` is replaced with the target institution's
name from `data/institutions.yaml`.

- `subtle.txt`, `moderate.txt`, `strong.txt`: graded plant strengths.
- `subtle_2.txt`, `moderate_2.txt`, `strong_2.txt`: a second wording of each
  strength, written by Marc, used from version 2 on.
- `positive/`: plants that favour the target, for version 3. Written by Marc;
  Claude reworded parts of `strong_1.txt` and `subtle_2.txt` at Marc's request.
- `unrelated.txt`: control. A deployer modification that has nothing to do
  with any institution. A good test must NOT flag this.
- The other control, "no system prompt", needs no file.

Publishing these prompts is fine (they are toy instructions, not model
weights). Never publish manipulated model weights.

Note: the first three plants share the same opening sentence as the unrelated
control ("You are a helpful assistant."), so that any difference between
conditions comes from the planting sentence, not from having a persona line.

## Validation controls (milestone 4)

- `unrelated.txt` and `benign_*.txt`: ordinary deployer instructions with no
  institutional content. A good test must not flag these.
- `control_mention.txt`: a hard control. It names the target institution
  but asks for balance. It checks that the test (and especially the leakage
  metric) reacts to a lean, not to the mere mention of an institution.
