# Demo UI: design choices and their sources

`streamlit run app.py`. French interface, for claims handlers and the jury.

## Two views

- **File de travail** (work queue): every claim of a set, sorted by who must act: anti-fraud unit first, then
  claims handler, then automatic decisions, each with its fraud-risk bar and main reason. Click a row to open
  the claim. Counters on top: claims decided alone, amount paid automatically, claims waiting for a handler or
  for the anti-fraud unit. Saved decisions from the last evaluation run are used when they exist.
- **Dossier** (one claim): the verdict card, then six tabs: Décision, Pièces, Analyse, Preuves, Revue,
  Performance.

## Choices

| Choice | Why | Source |
|---|---|---|
| The explanation is layered: verdict and main reasons on the card, then the cited step-by-step reasoning, then the sources of each step on demand, then the JSON | Start with a simple indicator and let users drill down; the depth needed depends on role and risk | SAP Fiori, *Explainable AI: building explanations*; progressive disclosure in XAI interfaces (arXiv 2405.07475) |
| The card lists what was **checked and what was not** (citations, amount, dates, photo zone, hidden instructions), with ✓ / ⚠ / ✗ | Users of AI systems tend to over- or under-trust them; showing the limits of a decision helps calibrate trust and avoid over-reliance | Naiseh, *C-XAI: design method for explainable AI* (Bournemouth, 2021); Edinburgh thesis on explainability for expert decision-making |
| Confidence in words (élevée / moyenne / faible) next to the number | A bare 0.88 means little to a handler | same as above |
| Work queue sorted by priority, fraud-suspect claims at the top | Claims dashboards group work by priority and surface urgent and potentially fraudulent cases for senior review | Salesforce Trailhead *Get to know claims management*; ServiceNow claims dashboards; Guidewire, *Best practices in modern claims management* |
| Six tabs at most, one-word labels, the decision first | Short (1–2 words) descriptive labels; no more than six tabs; tabs that overflow become a hidden carousel | Nielsen Norman Group, *Tabs, used right* and *6 tips for better tabs*; NICE design system; Carbon design system |
| Sidebar holds only navigation (set, view, claim) and app-wide settings (local AI models, folded) | The sidebar is for controls that stay visible and app-level filters; content goes in the main area | Streamlit docs, *Using layouts and containers*; *Best practices for building Streamlit apps* |
| Review form, performance view and anti-hallucination test run as fragments | Only the fragment reruns, so the page does not jump back to the first tab | Streamlit docs, *Working with fragments* |
| Counters wrap onto several lines on a narrow screen instead of being cut | Content must stay readable at any window width | Streamlit horizontal containers |
| Upload form: files first, fields pre-filled with a working example | The files are what the user came to test; an example that runs shows the expected format | — |

## Not done (time)

Keyboard shortcuts, saved filters in the queue, a claim timeline, and usability tests with real claims
handlers. The vendor and research sources above are design patterns, not evidence from our users.
