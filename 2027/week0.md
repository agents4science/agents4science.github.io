# Week-0 Setup — Do Before the First Class

*[AI Agents for Science](index.md), Winter 2027. Complete by **Friday, January 1**; the first session (Monday, January 4) assumes all of it works. This is the first graded deliverable.*

The course ships code from day one, so setup happens before day one. Four steps; most people finish in under thirty minutes.

1. **A laptop you will bring to every session**, able to run Docker: macOS, Windows 11 with WSL2, or Linux, with 8 GB+ of RAM. Chromebooks and iPads will not work — if that's what you have, write to me now and we'll arrange a fallback.
2. **Install** Python 3.11+ and [Docker Desktop](https://docs.docker.com/desktop/), and confirm `docker run hello-world` succeeds.
3. **Your gateway key** arrives by email in late December — one per student, your single course identity (model access, budget, traces, leaderboard). Treat it like a password. On Ubuntu, including WSL2, first run `sudo apt update && sudo apt install -y python3-venv`. Then:

   ```bash
   git clone https://github.com/agents4science/agent-starter
   cd agent-starter
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt && pip install -e .
   export AGENTS_GATEWAY_KEY=sk-...   # your key
   python smoke_test.py
   ```

   `SMOKE TEST PASSED` plus a link to your first trace means you are ready.
4. **Join the course GitHub team**: accept the invitation sent with your key, and confirm you can see the course organization.

If anything fails, post on the [course discussion board](https://canvas.uchicago.edu/courses/76903/discussion_topics) on Canvas before January 1 — setup problems are routine and fixable in minutes with help, and miserable to debug at 2:55pm on January 4. Students who arrive without a working setup spend session 1 doing this instead of the first lab.

What happens in session 1: you build a working tool-calling agent from scratch, in class. See [Lab 1](https://github.com/agents4science/agent-starter/blob/master/LAB1.md).
