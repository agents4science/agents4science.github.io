% Lab 1, defended
% CMSC 35370 — session 2
% Wednesday, January 6

## How the class predicted

*(calibration chart goes here: predicted tokens vs. actual, one dot per
person, diagonal = perfectly calibrated — generated Wednesday morning by
`course-infra/scripts/calibration_chart.py`)*

- Being wrong is expected. Being *less* wrong each week is the skill.
- Your writeup closes the loop against your own prediction, not the class's.

## The defense

Submitted work gets interrogated. Today, gently.

- "Explain this line."
- "Change it: make it print each tool call."
- Whoever typed it, if you can't do these, the lab isn't yours yet.

This happens every week, unannounced, to a few of you. It is most of what
"you may use any help you want" costs.

## Studio: the second tool

Add `read_file(name)` — restricted to the lab directory — and a task that
needs both tools in sequence:

> multiply the number in `data.txt` by 437

- What changed in your system prompt to make the model *chain* them?
- Note it in your writeup. This is Monday's material arriving early.
- Already chaining? The **cost challenge**: same PASS, fewest tokens.
  Current reference: ~800. Next Wednesday's bake-off breaks ties by spend.

## Before Monday

- Writeup in your work repo if not already in: what failed first,
  what it cost, one trace link
- Monday: tools, environments, MCP — and the problem bank posts next week
- This week's shelf (optional, like every week but week 6): Toolformer,
  and the MCP introduction — agents4science.dev/2027/readings.html
