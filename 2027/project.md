# The Default Project: The Reproduction Challenge

*[AI Agents for Science](index.md), Winter 2027. This is the project every team pursues unless it takes on an approved problem of its own (see [the project](index.md#the-project)); it is also the fallback if a proposed problem fails the week-6 gate or falls through mid-sprint.*

## The task

In weeks 7--9, your team of two builds a **reusable reproduction agent**---not a one-off script---and runs it against a portfolio of published papers, attempting end-to-end computational reproduction: Obtain the code and data, set up the environment, run the analysis, and compare outputs against the published figures and tables. Papers come from a curated set that the teaching staff has license-checked and pre-tested for feasibility, so no team's quarter dies to a broken artifact.

Everyone piloted this in week 5 (Bake-off 3: Reproduce one figure). The project is the full version: More papers, a real agent, and serious analysis.

## Two tracks

- **Breadth.** 2--4 papers, reproduced as far as the agent can get. Stresses robustness, generalization across repositories, and cost control.
- **Depth.** One genuinely hard paper, end to end. Stresses persistence, environment wrangling, and judgment about when to stop.

Ambitious extensions for either track: Apply a paper's method to a new dataset, or document an actual error in a published analysis.

## Deliverables

1. **The agent**, running on the course infrastructure.
2. **A pre-registered prediction per paper**, filed before the first attempt: Where the reproduction will break and what it will cost.
3. **A reproduction report per paper**: Reproduced, partially reproduced, or failed---with a *diagnosis* (missing dependency, undocumented parameter, data drift, genuine discrepancy, ...).
4. **Complete execution traces** for all attempts.
5. **A self-analysis**: Where your token budget went, where the agent got stuck, which failure modes you observed, and how the runs compared with your predictions---the course's themes applied to your own system.

## How you are graded

On the quality of the agent, the rigor of the reports, the correctness of the diagnoses, and the calibration of your predictions---**not** on whether the papers reproduce, which is not in your control. A well-documented failed reproduction with a correct diagnosis is a full-credit result. (It is also, scientifically, often the most valuable one.)

## Demo day

Demo day runs as a fair. Every team's agent attempts a **held-out paper it has never seen, live**, in parallel at the team's own table, while staff and project stakeholders circulate and results aggregate on the leaderboard; a few teams then run showcase attempts on the room screen. Nobody in the room, including you, knows whether yours will succeed. That is the honest test of whether you built an agent or a script.

## Why this project

The inputs are unambiguous, results are comparable across teams, and every hard problem in agentic AI appears along the way: Budgets, provenance, tool failures, knowing when to stop. The outputs are real contributions---collectively, the class produces a set of reproduction reports.
