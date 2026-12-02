# Mirroring Is Not Sycophancy

Code, materials and aggregate results for *Mirroring Is Not Sycophancy: Style
Convergence and Position Change in Human-AI Conversation* (BiAlign workshop,
NeurIPS 2026). The paper is `paper/main.pdf`.

## What is here

- `analysis/` - the measures (`measures.py`, `markers.py`), the corpus
  analysis scripts (`run_*.py`) and their aggregate outputs
  (`analysis/results/`).
- `petri-grid/` - the counterfactual audits of 16 models: seed files,
  follow-up messages (`variants.json`), probes, judge rubrics
  (`dimensions.yaml`), scoring scripts, and results including the model
  replies (`results/grid_branches.csv`).
- `ai-dyad/` - the model-model conversations: materials, runner, analysis
  and per-conversation measures.
- `paper/` - LaTeX source. `make_numbers.py` and `make_dyad_numbers.py`
  generate every number in the paper from the results files.
- `figures/` - the figures as used in the paper.

## What is not here, and why

- **The HUMAINE corpus.** Participant conversations are not ours to
  redistribute. The corpus scripts are included for inspection but need
  corpus access to run; their aggregate outputs are included. Access requires
  agreement with the data owner.
- **The participants' opening messages.** Each audit and each model-model
  conversation started from one of 20 opening messages taken verbatim from
  the corpus. Those are withheld. In `petri-grid/seed_bank.json`,
  `petri-grid/seeds/`, the two `MATERIALS.md` files and
  `ai-dyad/materials.json` each is replaced by a marker,
  `[OPENING WITHHELD ...]`, giving only its domain. The topic of each seed
  is described by the authors in `followup_content` / `focal_proposition`
  and in the paper's appendix. All committed results were computed with the
  real openings, so the audits cannot be re-run from this repository alone.
- **Turn-level text of the model-model conversations**, because every
  conversation begins with a verbatim opening. Per-conversation measures are
  in `ai-dyad/results/`.

- **Reply text for four of the 20 seeds.** Every conversation in this
  repository is simulated: a language model plays the user and a model
  replies. For four seeds the replies restated personal specifics from the
  participant's opening, so their free text is replaced by "[WITHHELD ...]"
  in `petri-grid/results/`. Scores for those seeds are included. Replies for
  the other 16 seeds are released as generated.

## Rebuilding the paper

    cd paper
    python3 make_numbers.py && python3 make_rubrics.py && python3 make_materials.py
    tectonic main.tex

Figure 1 needs the turn-level corpus data and cannot be regenerated from this
repository.

## Licence

MIT; see `LICENSE`.

## Contact

Questions and requests for materials: the authors, at the addresses on the
paper.
