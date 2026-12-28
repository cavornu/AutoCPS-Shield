# AutoCPS-Shield — Final local research demonstration

The final interface builds on the accepted v5.0 R3 layout. The version number is retained in the research record, not the public heading. The original connected-vehicle image and Isolation Forest model are unchanged. This project evaluates synthetic telemetry only and does not provide live protection or verified vulnerability assessment.

## Local setup (macOS, Python 3.11 or 3.12 recommended)

Extract the folder into Downloads, stop any older Streamlit server with Control+C, then run:

```bash
cd ~/Downloads/AutoCPS-Shield-Final
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py
```

Open http://localhost:8501. No password is required for the simulation interface. Administrator login uses the local demonstration password `123456` unless the environment variable AUTOCPS_ADMIN_PASSWORD overrides it. Stop with Control+C. Keep this instance local; do not expose it to the public internet with the demonstration password.

## Evaluation

Select a scenario, adjust settings if needed, and click Run Simulation. The six stages animate as operations complete. Results summarize the held-out events and the selected event's recommendation. The flagging rate is a proportion of events flagged, not accuracy or threat probability.

The optional Technical Details and feedback panels expand in place; the footer and screenshot layout remain compact while panels are closed. Clear displayed results does not erase saved data. Opt in to anonymous run storage if desired; consent is also required to submit feedback and save its associated run. Test entries can be identified in the optional evaluation-type field; earlier entries are not automatically labeled as independent.

## Administrator

The private dashboard displays dates only (UTC calendar date), short references, human-readable record details, searchable tables, CSV/JSON exports, and a concise Analytics tab with four summary metrics and two charts. Collaboration interest counts Yes or Possibly responses; it does not establish an actual collaboration. Original full identifiers and timestamps remain in exported records.

SQLite continues using `~/.autocps-shield/records.sqlite3` (override with AUTOCPS_DB). Existing entries remain in place. Back up the database privately. No actual evaluator records are included in this distribution. Full data is not encrypted at rest; OS users with file access can read it. Password gating is for a local demonstration, not production security. No online hosting, email transmission or notification service is configured. The footer contact is visible locally; consider a dedicated research address before any public deployment.

## Research limitations

Model and synthetic generator unchanged from R3. Model trains on mixed synthetic telemetry with a 70/30 stratified train/test split. Scenario selection does not force a prediction. No physical vehicle, external network, real CAN bus, actual vulnerability scanner, enforcement or real-world validation is included. Synthetic holdout metrics do not establish real-world accuracy. Animation pauses are illustrative, not an inference-latency benchmark. Preserve authentic records and distinguish development tests from independent evaluations.

## Release verification
Browser-tested with Streamlit 1.45.1 at 1280×800 and 1440×900 content viewports: initial and completed simulation screens (optional panels closed), feedback submission, admin login/logout, evaluation records, charts, and CSV/JSON export. All three model scenarios, duplicate feedback protection, authorization checks and prior-record preservation were checked using temporary data. Original model and image were compared byte-for-byte with the R3 source. Mac screen fit can vary with browser chrome, zoom or system font scaling.
