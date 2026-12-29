# AI Agents for Science --- Winter 2027

*CMSC 35370-1, The University of Chicago. Instructor: Ian Foster. Winter quarter 2027, January 4 -- March 10, Mondays and Wednesdays 3:00--4:20pm, room TBA.*
<!-- TODO: room (when assigned) — request a flat active-learning room: tables, power, two screens (briefing + fleet dashboard); ask before winter assignments finalize. TA names, office hours -->

The 2027 edition of [AI Agents for Science](../Class/) is rebuilt around a single principle: **you learn agents by running them, breaking them, and fixing them**. Lectures are compressed into short briefings; most class time is lab and studio. Every student ships something every week, and the class itself operates as an instrumented agent deployment: every student receives a token budget with a visible governor, agents act through sandboxed tools, and the instructors supervise the fleet through an oversight dashboard. When your agent exhausts its budget or gets hijacked by a malicious web page, the trace goes on the screen and the room diagnoses it.

A frontier model can write most of the code in this course in one shot. It cannot answer for an agent that runs for hours against a real environment on a finite budget: decide what is worth attempting, predict what it will cost, diagnose why it failed, and say what deserves trust. The course grades those judgments. You may use agents for everything; you must be able to defend everything.

The course serves both **computer scientists** (how do we build and govern these systems?) and **domain scientists** (what can they do for my science, and when should I trust them?). No prior agent experience is required; comfort with Python and the command line is assumed.

## Format

Two 80-minute sessions per week (MW 3:00--4:20pm). Each session opens with a briefing of at most 20 minutes---usually a narrated live agent run rather than slides, failures included---and the remainder is hands-on lab and studio work. Studio work runs in pairs with rotating roles: one drives; the other watches the live trace, reports what the agent is doing, and tracks spend against the plan. The instructor's fleet dashboard stays on a room screen throughout; help goes to whoever it shows stuck, not whoever raises a hand first.

Three recurring rituals:

- **Bake-offs.** Several times during the quarter, everyone's agent attempts the same scientific task on a shared harness, with results on a class leaderboard. Before each one, the class predicts the leaderboard; scoring runs live in the closing minutes of the session, predictions against results. Some bake-offs fix the spend and score what you achieve within it. Graded on participation and writeup, not rank.
- **Failure autopsies.** Each session, two students present their *worst* agent traces of the week: symptom first (final output, cost, duration), and the room commits to a diagnosis before each trace is opened.
- **Red-team week.** In week 6, you attack each other's agents with adversarially crafted content, then measure which defenses work.

## The project

The spine of the course is the **reproduction challenge**: build an agent that attempts end-to-end computational reproduction of results from published papers (paper + data + code in; reproduction report + full execution trace out). Reproducibility is a scientific problem in its own right, the task is unambiguous, and every hard issue in agentic AI shows up on the way: cost control, tool failures, provenance, knowing when to stop. Full specification, tracks, deliverables, and grading: [the default project](project.md).

In the final three weeks, teams of two either push the reproduction challenge further or take on a **problem they propose themselves**: a concrete task a named stakeholder wants done---a recurring analysis in your research group, a backlog of instrument logs, a tool your collaboration keeps wishing existed. A problem bank seeded from instructor and course projects is posted in week 2 for teams without a problem of their own, and external research groups are welcome to contribute to it ([contributing a problem](clients.md)).

Four commitments make a proposed problem gradeable. A one-page specification---goal, success criteria, out of scope, and the class of held-out input for demo day---is due at the end of week 3 and approved, possibly after one revision, in week 4. Data and code access is demonstrated by week 5: the agent touches the real data, even trivially. A named stakeholder outside the team (advisor, labmate, problem contributor) spends thirty minutes a week with the team during the sprint. And the success criteria are pre-registered, so the demo is judged against what was promised. The stakeholder selects the actual held-out instance with the staff by the end of week 9; the team first sees it at the demo. The gate is the end of week 6---approved specification and demonstrated access, or the team takes the reproduction track. Nobody's grade depends on a third party's responsiveness, and a team that loses a member merges into another or continues solo with adjusted scope, settled at the gate.
<!-- TODO: seed and post the problem bank before week 2 (Jan 11); fold in external contributions as they arrive -->

## Schedule

| Week | Dates | Briefing themes | Lab / studio | Deliverable |
|---|---|---|---|---|
| 1 | Jan 4, 6 | What is an agent? From models to agents | Build a bare agent loop from scratch (no framework, ~100 lines) | Working tool-calling agent, defended live |
| 2 | Jan 11, 13 | Tools, environments, MCP | Add search and sandboxed code execution; your traces are captured from day one; problem bank posted, project teams form | Instrumented agent; **Bake-off 1:** data extraction |
| 3 | Jan 20 only *(no class Jan 18, MLK Day)* | Memory, persistence, budgets | Add memory; meet your budget governor | Agent that survives budget pressure; **project spec due** |
| 4 | Jan 25, 27 | Literature agents; RAG | Synthesis with verified citations; **autopsies begin** (one per session); spec feedback and revisions | **Bake-off 2:** evidence gathering, claims checked |
| 5 | Feb 1, 3 | Data and code agents | Sandboxed analysis of real datasets | **Bake-off 3:** reproduce one figure from a published paper; **project data access demonstrated** |
| 6 | Feb 8, 10 | Security: control--data ambiguity, enforcement | **Red-team week:** attack week-5 agents; compare prompt guardrails vs. sandbox enforcement | Attack + defense writeup; **project gate:** approved spec + demonstrated access, or reproduction track |
| 7 | Feb 15, 17 | Multi-agent systems and delegation; project launch | Project sprint 1 | Project plan + first traces |
| 8 | Feb 22, 24 | Agents for scientific facilities; evaluation | Project sprint 2; standups | Working prototype |
| 9 | Mar 1, 3 | What agents mean for computer science | Project sprint 3; dress rehearsals | Final prototype |
| 10 | Mar 10 only *(Mar 8 is reading period)* | --- | **Demo day,** run as a fair: every team's agent attempts its held-out task live, in parallel, at its own table; selected showcase runs on screen | Demo, report, and your best + worst trace |

Each week posts two papers worth your time---one foundational, one current---building on the [2026 curriculum](../Class/curriculum.md). They are optional, with one exception: read the prompt-injection paper before red-team week; your attacks will be better for it.
<!-- TODO: curate the per-week shelf from the 2026 curriculum -->
<!-- Decided 2026-12-28: readings optional (no graded surface exists for them); week-6 exception is load-bearing. -->


## Grading

Weekly labs and bake-off writeups 40%; project (plan, prototype, demo, report) 40%; autopsy presentation and participation 20%. Using agents to do the work is not cheating but the point; you must disclose how, you are responsible for everything you submit, and you must be able to defend it: explain or modify any line, justify any claim, on request. Lab and bake-off writeups open with a prediction of where the agent will fail and what it will cost, and close with the postmortem; calibration counts toward the writeup grade.

## Infrastructure

All students work through a course gateway that provides per-student model access, token budgets, and automatic trace capture, with sandboxed tool execution and a shared bake-off harness. Setup happens before the quarter: see the [week-0 assignment](week0.md). The components are described in the [instrument development plan](instruments.md). Token budgets are provided; you will not pay for API access.

---

*Previous edition: [Autumn 2025](../Class/).*
