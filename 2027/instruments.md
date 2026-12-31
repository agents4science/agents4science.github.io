# Instrument Development Plan --- Winter 2027 Course

*The software that runs [the course](index.md), and doubles as reference implementations for an open research program on governing agentic systems.*

The course operates as an instrumented agent deployment: every student agent runs against a budget, acts through sandboxed tools, leaves a complete trace, and is supervisable from an instructor dashboard. These are the same mechanisms the research program studies (budget governance, enforcement placement, failure attribution, oversight at scale), so each course instrument is also a research deliverable.

## Instruments

### I1. Course gateway (keystone; new build)

A model-access proxy through which all student agents call LLM APIs: per-student keys, token metering, hard and soft budget caps, complete request/response logging, and model-agnostic routing. One component provides budgets, traces, and provider independence at once; everything else attaches to it. Build on an existing open-source LLM proxy rather than from scratch.

> *Status (Dec 16): deployed on AWS. Account credentials arrived and the production stack (gateway, trace store, database) runs on an EC2 instance with encrypted volumes and no public ports beyond SSH. The commercial lane is Bedrock --- Claude Haiku 5.5 general, Claude Sonnet 5.5 reasoning, so model pinning is done on both lanes --- invoked through an instance role that can call models and nothing else; no provider keys are stored on the VM. Both lanes verified end to end, locally and in production; a \$2,500/month account-level budget alarm backstops the gateway's own caps. Argonne lanes (Dec 10) target Inkling on Tara after two rounds of ALCF catalog drift. Later the same day: agents4science.dev registered and TLS live --- the gateway serves at https://gateway.agents4science.dev (certificate valid past demo day, auto-renewing), public API docs disabled after a certificate-transparency scanner found them within seconds, public SSH closed in favor of an IAM-authenticated tunnel. Starter-kit defaults now point at production; the week-0 smoke test and week-1 lab check both pass against it on a capped TA trial key. Argonne lanes live in production too (Dec 16 evening): the Globus token refresh runs on the VM as a systemd timer, and both argonne-* models answer through the public gateway --- the instructor's personal credential stands in until ALCF confirms a service credential. Trace viewer exposed for staff the same day (traces.agents4science.dev, TLS + password; per-student views remain I4 work). Dec 21: course staff onboarded on capped keys (the TA plus four group members), and their fresh-machine runs produced the first field fixes --- documentation gaps in week 0 and lab 1, a starter-kit trace exporter that assumed a local viewer, and a budget refusal that named the numbers but not the next step (the gateway now appends one; verified in production). Dec 27: the same bench caught the week-1 prompt failing on every frontier-lane call (the model refuses to write out its reasoning; the fix --- ask for a plan instead --- arrived as a staff pull request) and a silently expired Argonne credential; a watchdog now probes all four lanes every two hours and emails on any state change. Dec 28: all 36 enrolled students provisioned --- \$25 keys, GitHub invitations, private work repos from a template --- and keys emailed, four days ahead of the week-0 deadline. Remaining: granting each student push access to their repo as invitations are accepted (scripted, runs Jan 2--3). Dec 30: two more staff pull requests fixed week-0 setup on Ubuntu and WSL2, and GitHub's seven-day invitation expiry surfaced before class rather than during it (two staff re-invited; student invitations lapse Jan 4, so the Jan 2--3 pass re-invites stragglers). 15 of 36 students had run the smoke test by Dec 30, two days before the deadline.*

Security requirements (student traces are course records): TLS on all connections, encryption at rest, role-based administrative access with University 2FA, students able to access only their own sessions, access logging, no unauthenticated endpoints.

### I2. Budget governor (adapt [Bursar](../Bursar/))

Policy layer on the gateway: Allocations, burst behavior, back pressure, and a per-student usage dashboard. Course role: Week-3 lab and quarter-long cost control. Research role: Reference budget-governance implementation.

> *Status (Oct 13): Mostly built --- hard caps enforced at the gateway; tiered spend report (`scripts/budget_report.py`, cron-able) for soft warnings; instructor fleet-budget panel and a student self-service usage page (key self-lookup, no admin credentials) in the console. Remaining: burst policy and email delivery of warnings; Bursar concepts transfer if the policy layer grows. Dec 16: joint spend dashboard (`scripts/spend_dashboard.py`) renders Bedrock real dollars beside ALCF shadow dollars from gateway records --- daily by lane, per model, per key against caps, with AWS-billed actuals as a cross-check.*

### I3. Tool sandbox and permissions (adapt [Resource Rights](../ResourceRights/))

Containerized code execution plus capability-scoped tool access mediated at the tool layer (MCP), so an agent's permissions are set by policy, not prompt. Course role: All labs from week 2; the week-6 enforcement-placement experiment. Research role: Reference enforcement mechanism.

> *Status (Oct 13): Execution sandbox WORKING --- course Docker image (pinned deps + course_kit) and a runner with CPU/memory/pid/time limits, read-only submission mounts, and an internal-only network where just the gateway and trace store are reachable (egress verified blocked). Remaining: MCP permission wiring into the gateway path; Resource Rights delegation prototype transfers there.*

### I4. Trace store and viewer

A common trace schema (every model call, tool call, and observation, with costs), durable storage keyed by student and session, and a web viewer good enough to scrub through a session in class. Course role: Weekly autopsies. Research role: The atlas ingestion format.

> *Status (Oct 12): WORKING --- OpenTelemetry callback to Arize Phoenix, verified with live traffic: full request/response content, usage, and per-student identity in spans. Session grouping wired via request metadata (filter by session id in the viewer); remaining: production deployment. The session convention now ships in the student starter kit ([agent-starter](https://github.com/agents4science/agent-starter)): `course_kit.trace` gives every student named, grouped traces with zero OTel exposure. Dec 21: client-side span export made opt-in after a staff run on a fresh machine hit retry noise; gateway-side capture is the only required path.*

### I5. Oversight dashboard

Instructor view over the fleet: Live usage, recent sessions, budget and anomaly flags, escalations. Version 0 is usage plus trace links; refinement during the quarter is itself an oversight-design exercise.

> *Status (Oct 13): V0.5 --- console shows live sessions, replay, and a fleet budget panel with per-student spend bars; gateway admin UI covers usage by key. Remaining: anomaly flags and escalations.*

### I6. Bake-off harness and leaderboard

Task specification, runner, scoring, and a class leaderboard, built on existing open evaluation tooling. Course role: Bake-offs 1--3 and the reproduction challenge. Research role: The fidelity-tier environment pattern.

> *Status (Nov 9): V0 WORKING --- YAML task sets, sandboxed per-student runs under their own keys, correctness/cost/time scoring (cost from gateway spend deltas), and a generated leaderboard; validated on live Argonne-lane models with reference submissions (a tool-using agent beat a naive one 4/4 to 2/4, at a third the cost). Remaining: richer task types (tool provisioning, datasets) and a web leaderboard. Dec 10: ReplicationBench bridge built (masked-manuscript tasks run through the gateway against sandboxed execution, tolerance-scored) --- first open-model probe run on Inkling; the near-miss traced to a prose-vs-equation contradiction in the source paper, a ready-made autopsy artifact. Dec 28: Bake-off 1 rewritten to match the schedule (data extraction): seeded files mounted read-only at /data, a mixed-units trap task worth double points, broader refusal checks; the week-2 reference scored 8/8 at \$0.0067 through the full harness. Submissions that sandbox their own code get an AGENTS_SANDBOXED flag --- inside the already-jailed course container, direct execution is permitted and docker is not.*

### I8. Labeling pipeline (phase 2)

LLM judges plus a human-validation interface, seeded by autopsy sessions. Built during weeks 3--6, once real traces exist.

> *Status: Does not exist; correctly deferred until real traces accumulate. (I7, a consent and redaction module for an IRB'd trace-donation study, was cut 2026-11-30 when the study was dropped; its stage-1 export skeleton survives in course-infra.)*

### Found assets beyond the instrument list

The [Capabilities](../Capabilities/) tutorials contain a dozen-plus worked agent examples (local agents, dashboards, multi-agent coordination, long-lived agents, governed tool use, scaled inference) --- most of the week 1--2 lab starter material already exists and needs adaptation to the gateway, not authoring.

## Model supply: Two lanes

The gateway routes to two model lanes with assigned roles.

**Commercial frontier (default lane).** Labs, projects, and bake-offs run on frontier commercial models: The course lives or dies on whether student agents work, and long-horizon tool use is where frontier models retain a reliability edge. Funded by sponsored credits or purchase order (initiated in sprint 0).

**Argonne inference service, open models (second lane).** Four jobs where it is better, not just cheaper: (1) Red-team week---deliberate injection attacks without vendor safety filters or terms-of-service confounds, on premises; (2) bulk background workloads---LLM judges, bake-off scoring, synthetic content generation; (3) a standing open-vs-frontier comparison---bake-offs optionally run on both lanes, with a model column on the leaderboard; (4) overflow if the commercial budget runs hot. Traces on this lane never leave the premises. Lane usage is shadow-priced against student budgets (~half of frontier rates) even though lab inference is free to the course: Cost-awareness applies on every lane, and the open-vs-frontier tradeoff stays real rather than zero. Constraints: Request the allocation in sprint 0; schedule nothing graded solely on this lane (maintenance windows); the gateway provides a tool-calling shim for open-model API differences.

## Accounts and access

Target: **One new credential per student.** The gateway key is each student's single course identity---model access on both lanes, budget enforcement, trace attribution, and login for the trace viewer and leaderboard. Students additionally need only a GitHub account (added to a course team in this org) and their CNetID.

Deliberately *not* required: Commercial provider accounts (the gateway holds the keys; no side door around budgets or trace capture); individual ALCF accounts (the Argonne lane is served through a project-level service credential under the instructor's allocation---to be confirmed in sprint 0, since individual ALCF account processing for 30 students, including foreign nationals, would not complete by January); sandbox accounts (local containers on student laptops for labs; the course sandbox service authorizes by gateway identity for bake-offs and projects). Teams on self-proposed problems demonstrate working data and code access by week 5 (any external accounts are the problem contributor's to provision), so no project account depends on course infrastructure.

**Week-0 setup assignment** (sent before the quarter; verified before session 1): Gateway key issued and smoke-tested, GitHub handle in the course team, Docker installed and working.

## Timeline (October 2026 → March 2027)

| Sprint | Through | Goal |
|---|---|---|
| 0 | late Oct | **Done 2026-10-11:** Gateway base = LiteLLM Proxy, trace schema = OpenInference-compatible JSON, sandbox = Docker (ADRs in [course-infra](https://github.com/agents4science/course-infra)); skeleton smoke-tested (keys, budgets, routing). Remaining: Commercial credit procurement; ALCF allocation + service credential. |
| 1 | mid Nov | **I1 MVP + I4 callback:** Gateway deployed (AWS, TLS, pinned models) with per-student keys, hard caps, and full request/response trace capture. |
| 2 | end Nov | **I3 + I4 v0:** Sandboxed execution, lab tool set, trace viewer. |
| 3 | mid Dec | **I2, I5, I6 v0:** Governor policies, instructor dashboard, bake-off harness; week-6 red-team content pack. |
| Dry run | late Dec | TAs run weeks 1--2 labs end to end on the production stack. |
| Freeze | Jan 2 | Tag v1.0. During the quarter: Fixes only on I1--I6; build I8. |

**Priorities.** P0 (class cannot run without): I1, I3, I4. P1: I2, I5, I6. P2: I8.

**Staffing.** Instructor and one appointed TA, plus a floor rotation of four group members: two on the floor each ordinary session, all four for week 1, the red-team week, and demo day, routed by the fleet dashboard. A mentor bench of guest contributors each own one week (briefing as a live run + studio design, dry-run in January). Mentors and floor staff coach; grading stays with appointed staff, and a second appointed TA or grader remains the sharpest gap. Coding agents are used throughout for implementation, with the development itself instrumented---the toolchain eating its own output is part of the research program.

**Risks.** (1) Token provisioning logistics (per-student access under an institutional or sponsored account) --- resolve in sprint 0. (2) Scope creep --- the gateway is the only novel P0 component; everything else adapts existing code or tooling.

## Resources (assuming 30 students)

**Tokens.** Budget roughly 50M tokens per student for the quarter (weekly labs at 2--5M tokens, bake-off bursts, and a long-horizon project tail), enforced by the governor. With ~30% overhead for TA and instructor use, the December dry run, red-team sweeps, LLM judges, and development itself: **2--3B tokens total**, roughly \$10--20K at blended list prices (\$300--500 list-equivalent per student). Hold a 30% reserve unallocated; running dry in week 7 is the most demoralizing failure available. Procurement, not amount, is the risk: Sponsored education credits or a purchase order must be initiated in sprint 0.

**People.** TA-1 (infrastructure): The committed engineering quarter---but note the build happens in November--December, before winter TA appointments begin, so the autumn gap (~2 person-months) needs RA, RSE, or hourly funding. TA-2 (course operations): At 30 students with weekly deliverables, one person cannot both run infrastructure and grade; a second TA or grader is strongly recommended. Instructor plus two TAs gives a 1:10 ratio during studio time, about the floor for hands-on teaching.

**Compute and hosting.** Decided: AWS via the University of Chicago's enterprise agreement. An always-on instance hosts the gateway, trace store, and dashboards (~\$100--200/month); burst sandbox capacity runs during labs and bake-offs (~\$200--400/month in-quarter); trace storage in S3 (tens of GB---trivial). Under \$2K for the quarter. Security configuration follows the security requirements above. Sprint-0 confirmations: the enterprise-account route, and whether the University requires a security review for systems holding student records.

**Content.** The reproduction paper set (15--30 papers with code and data, license-checked, *pre-tested by TAs for feasibility*---2--3 weeks of curation; artifact-badged papers are the shortcut); the week-6 red-team pack; the project problem bank, seeded from instructor and course projects and posted by week 2 (external contributions welcome but not load-bearing).

| Item | Estimate | Likely source |
|---|---|---|
| Tokens (2--3B) | \$10--20K list | Sponsored credits |
| TA-2 (winter) | 1 TA quarter | Department |
| Autumn engineering (~2 person-months) | \$15--25K loaded | RA/RSE/hourly |
| Hosting + sandbox compute | <\$1--2K | Campus/lab in-kind |

## Mapping to the research program

| Instrument | Course use | Research thrust |
|---|---|---|
| I1 gateway + I4 traces | All labs, autopsies | T1 failure atlas (ingestion format) |
| I2 governor | Week 3, cost control | T3 anticipatory budgets |
| I3 sandbox/permissions | Week 6 red team | T4 enforcement placement |
| I5 dashboard | Fleet supervision | T7 oversight economics |
| I6 harness | Bake-offs, reproduction challenge | T2 continuum environments |
| I8 | Autopsy labels | T1 labeling pipeline |
