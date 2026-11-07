# EC503 Project: Credit-Card Fraud Detection

Spencer Aldrich, Samantha Scanlon. EC503 Fall 2026.

We compare supervised classifiers (trained on labeled fraud/legit transactions) with unsupervised anomaly detectors (no labels) on real credit-card data and on synthetic data.

- `PROGRESS.md`: what's done, who's doing what, decisions made
- `code/README.md`: how the code works and how to add to it

## Contents

| Folder / file | Contents |
|---|---|
| `PROGRESS.md` | Task status, decisions, log |
| `code/` | Python code |
| `code/fraudlab/` | Shared tools: data loading, evaluation, metrics, plots |
| `results/` | Result tables (.csv) and plots (`figures/`) |
| `Proposal/` | Submitted proposal |
| `Literature/` | Cited papers |
| `project_feedback.md` | Prof. Ishwar's topic feedback |
| `project-information-f26.pdf` | Project requirements |

The real dataset is not stored in the repo. The code downloads it on first run.

## Setup (once)

1. Install Python 3.12 from https://www.python.org/downloads/. When the installer finishes, double-click `Install Certificates.command` in the Finder window that opens.
2. Install GitHub Desktop from https://desktop.github.com/ and sign in.
3. Accept the repo invite (email or GitHub notifications).
4. In GitHub Desktop: File > Clone repository > `spaldrich13/ec503-fraud-detection` > Clone. It is saved to `Documents/GitHub/ec503-fraud-detection`.
5. In GitHub Desktop: Repository > Open in Terminal. Then move into the code folder:
   ```
   cd code
   ```
6. Install the Python packages:
   ```
   pip3 install -r requirements.txt
   ```
7. Run the checks:
   ```
   python3 check_harness.py
   ```
   The first run downloads the dataset (about 1 minute). The last line should be `All checks passed.`

All commands are run from the `code/` folder.

## Workflow

1. In GitHub Desktop, click Fetch origin, then Pull origin if it appears.
2. Make your changes.
3. Run `python3 check_harness.py`.
4. Add a line to the log in `PROGRESS.md`.
5. In GitHub Desktop, write a short summary, click Commit to main, then Push origin.

Pull before starting each time. Only edit your own files (listed in `PROGRESS.md`). Small edits to `PROGRESS.md` can also be made on the GitHub website with the pencil icon; pull afterwards.

## Common errors

| Error | Fix |
|---|---|
| `command not found: python3` | Python isn't installed. Run the installer. |
| `No such file or directory: 'check_harness.py'` | You're not in `code/`. Run `cd code`. |
| `ModuleNotFoundError: No module named ...` | Run `pip3 install -r requirements.txt` again. |
| `SSL: CERTIFICATE_VERIFY_FAILED` | Run Applications > Python 3.12 > Install Certificates.command. |
| GitHub Desktop says "behind" | Pull origin. |
| GitHub Desktop shows a conflict | Don't force anything. Message Spencer. |
