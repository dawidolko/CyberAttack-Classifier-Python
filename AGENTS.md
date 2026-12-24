# AGENTS.md

Guide for agents working on the cyber attack classifier. Add a section per area as conventions
emerge — do not pad sections with content that is not established yet.

## What this project is

A supervised multiclass classification study on a Kaggle network-attack
dataset, using a random forest as the primary model with gradient boosting and
k-NN for comparison, and a Streamlit dashboard for the analysis.

Read [README.md](README.md) first — it documents the architecture and the
commands used day to day.

## Language

**UI copy and code comments are English.** Labels, buttons, validation messages,
page titles, empty states and error text are all English. User-supplied data is
rendered exactly as entered and never normalised.

## Comments

Comments explain **why**, not what. The code already says what it does.

- Use multi-line block comments for anything that needs explaining; avoid
  trailing one-line comments tacked onto the end of a statement.
- A comment that restates the code is deleted rather than reworded.
- Document the constraint, the trade-off or the failure mode that made the code
  look the way it does — that is the part a reader cannot recover from the code.

## Experiments

Results must be reproducible. A fixed seed is set once and threaded through
every split and every estimator; changing it silently invalidates the numbers
already written up in the README.

Scaling and encoding happen **inside** the cross-validation pipeline so the
transform never sees the test fold. Fitting a scaler on the full frame before
splitting leaks the test distribution into training and inflates every metric.

Never quote a metric in prose that is not in a generated results file.

## Before finishing

- [ ] The experiment script runs end to end and regenerates `results/`.
- [ ] Every metric quoted in the README comes from a generated results file.
- [ ] The random seed is unchanged, or the README numbers were regenerated.
- [ ] No secrets or dataset credentials committed.
- [ ] Copy is English.

<!-- standard:start -->
## Shared rules

The same in every repository of the owner. Their source is `standard/` in [dawidolko/dawidolko](https://github.com/dawidolko/dawidolko/tree/main/standard).

- Code, file names, commits and docs are in English. Visible texts live in the language files, with the same keys in every language, where the project has them.
- A source file opens with one block comment that says what it is for. No other comments unless the reason cannot be read from the code, and then as a block.
- Never invent a number, a review, a client or a source. An unknown value stays empty.
- Never commit a secret. Keys come from the environment.
- A change that a user can see updates `README.md`, `CHANGELOG.md` and the docs in the same commit.
- Interface: WCAG 2.2 AA, no sideways scroll at 320 px, reduced motion respected. Look at real pictures before calling it done (skill `ui-review`).
- Commits are short, in the imperative, and carry no trailers of tools.
- Skills for this repository: `release`, `repo-standard`, `ui-review`.
<!-- standard:end -->
