% AI Agents for Science
% Ian Foster — CMSC 35370, The University of Chicago
% Winter 2027 · MW 3:00–4:20 · agents4science.dev/2027

## How this course works

- You learn agents by **running them, breaking them, and fixing them**
- Briefings of at most 20 minutes; the rest of every session is studio
- You ship something every week
- The class is itself an instrumented agent deployment:
  your key, your budget, every trace captured

## The bet this course makes

A frontier model can write most of the code in this course in one shot.

It cannot answer for an agent that runs for hours, against a real
environment, on a finite budget:

- decide what is worth attempting
- predict what it will cost
- diagnose why it failed
- say what deserves trust

**The course grades those judgments.**

## Live run

*(watch the trace, not me)*

## What you just watched

- A **loop**: call the model, do what it asks, show it what happened, repeat
- `ACTION:` → tool runs → `OBSERVATION:` → back to the model
- `FINAL:` — or a stop condition cuts it off
- An agent that cannot stop is not an agent, it is a bill
- Every step of that run is in the trace viewer, priced

## Your equipment

- **One key = your course identity**: model access, budget, traces, leaderboard
- Four model lanes through one gateway:

| lane | what it is |
|---|---|
| `frontier-general` | commercial model, the default |
| `frontier-reasoning` | stronger commercial model |
| `argonne-general`, `argonne-coder` | open models on Argonne hardware |

- Traces: every call, grouped by session, on the course viewer
- Your private `work-<cnetid>` repo: all submissions live there

## The rules

- **Use any help you want — AI included.** Have Claude write the whole thing.
- But you must **defend every line**: explain it or change it on request,
  live, on Wednesday. If you can't, the lab isn't yours yet, whoever typed it.
- Every lab opens with a **prediction** (where it fails, what it costs)
  and closes with the postmortem. Calibration is graded.
- Budgets are hard caps. Hitting one is routine; tell staff, we review and top up.

## Three rituals

- **Bake-offs** — everyone's agent, same task, shared harness; the class
  predicts the leaderboard, scoring runs live; graded on writeup, not rank
- **Failure autopsies** — two students per session present their *worst*
  trace; the room commits to a diagnosis before the trace is opened
- **Red-team week** (week 6) — attack each other's agents, then measure
  which defenses worked

## The quarter

| weeks | what happens |
|---|---|
| 1–3 | build: agent loop, tools, sandboxed execution, memory, budgets |
| 4–6 | literature agents, data agents, security; red-team week; **project gate** |
| 7–9 | project sprint |
| 10 | **demo day**, run as a fair |

Bake-offs in weeks 2, 4, and 5. Project spec due end of week 3.

## The project: the reproduction challenge

Weeks 7–9, in pairs: a **reusable reproduction agent**, run against
published papers — code and data in, reproduction report and full trace out.

- **Breadth** track: 2–4 papers, as far as the agent can get
- **Depth** track: one hard paper, end to end
- Papers are license-checked and pre-tested; nobody's quarter dies
  to a broken artifact

Graded on the agent, the reports, the **diagnoses**, and your calibration —
**not** on whether the papers reproduce. A well-documented failed
reproduction with a correct diagnosis is a full-credit result.

## Or: a problem you propose

A concrete task a **named stakeholder** wants done — from your research
group, your collaboration, or the course problem bank (posted week 2).

Four commitments make it gradeable:

1. One-page spec (goal, success criteria, out of scope, held-out input
   class) — end of week 3
2. The agent touches the real data by week 5
3. The stakeholder gives the team thirty minutes a week
4. Success criteria are pre-registered; the demo is judged against them

Gate at end of week 6: approved spec + demonstrated access,
or the team takes the reproduction track.

## Demo day

- A fair: every team's agent attempts a **held-out task it has never
  seen, live**, in parallel, at its own table
- Your stakeholder picked the instance; you see it when everyone does
- Nobody in the room — including you — knows whether yours will succeed

## Grading

- Weekly labs and bake-off writeups — **40%**
- Project: plan, prototype, demo, report — **40%**
- Autopsy presentation and participation — **20%**

Disclosure, defense, and calibration run through all three.

## Today: Lab 1

Build the loop you just watched, from scratch. ~100 lines, no framework.

- Pairs: one **drives**, one **watches the live trace** and narrates;
  swap halfway. Submission is individual.
- Before your first run: `PREDICTION.md` — where will it fail, what will it cost
- Done when `python smoke_test.py --lab yourfile.py` passes
- Due Wednesday 3:00pm in your work repo; defended live Wednesday

Done early? The stretch: a second tool — then the **cost challenge**:
the same PASS, fewest tokens. The reference does it in ~800. Beat it.

Setup not working? Tell a staff member **now** — they'll pull you aside
and fix it while everyone else builds. Don't sit on it.

Stuck more than 10 minutes: raise a hand. The dashboard sees you either way.
Stuck tonight: the discussion board on Canvas.

This week's optional shelf: the ReAct paper — the loop you built today,
as a paper — at agents4science.dev/2027/readings.html
