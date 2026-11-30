"use strict";

const roles = ["coordinator", "travel", "finance", "program"];
const encoder = new TextEncoder();
const bytes = value => encoder.encode(value).length;
const select = id => document.getElementById(id);
const controls = ["agents", "duration", "distance", "budget", "policy", "verified"];
const keyEvents = {
  approval: "Rivera · Park $285 · approval requires a step-free room",
  original: "H42 · Rivera R1 · Chen R2 · cancel individually before noon",
  cap: "Invited-speaker travel cap $300 for this trip",
  venue: "Workshop moved near Park",
  hold: "Rivera · P17 nonbinding hold request timed out",
  access: "Park entrance verified; room unverified",
};
const classify = event => {
  const prefix = ["Organizer:", "Harbor H42:", "Finance:", "Program:", "Vendor:", "Park confirms"];
  return Object.keys(keyEvents)[prefix.findIndex(value => event.text.startsWith(value))];
};

function compress(memory, incoming, cap, policy) {
  const items = [...memory, ...incoming];
  if (policy !== "recent") {
    for (const event of items) {
      if (!event.line) {
        const key = classify(event);
        event.key = key;
        event.line = policy === "structured" && key ? `[${event.number}] ${keyEvents[key]}`
          : policy === "summary" && key === "approval" ? `[${event.number}] Rivera approved for accessible Park, $285.`
          : policy === "summary" && key === "access" ? `[${event.number}] Park entrance accessible.`
          : key ? `[${event.number}] ${keyEvents[key]}` : "";
      }
    }
  }
  const candidate = items.filter(event => event.line).reverse();
  const kept = [];
  for (const event of candidate) {
    if (bytes([event.line, ...kept.map(item => item.line)].join("\n")) <= cap) kept.unshift(event);
  }
  return kept;
}

function simulate(events, agentCount, cap, policy, verified) {
  const active = roles.slice(0, agentCount);
  const memory = Object.fromEntries(active.map(role => [role, []]));
  const queue = Object.fromEntries(active.map(role => [role, []]));
  const limits = Object.fromEntries(active.map((role, index) =>
    [role, Math.floor(cap / agentCount) + Number(index < cap % agentCount)]));
  const frames = [];
  function flush() {
    for (const role of active) {
      if (!queue[role].length) continue;
      const before = memory[role].map(item => item.line).join("\n");
      memory[role] = compress(memory[role], queue[role], limits[role], policy);
      queue[role] = [];
      frames.push({type: "save", role, before, memory: memory[role].map(item => item.line).join("\n")});
    }
  }
  for (const event of events) {
    const role = agentCount === 1 ? active[0] : event.role;
    const item = {...event, key: classify(event)};
    if (policy === "recent") item.line = `[${String(event.number).padStart(4, "0")}] ${event.role}: ${event.text}`;
    queue[role].push(item);
    frames.push({type: "event", ...event, recipients: [role]});
    if (event.number % 20 === 0) flush();
  }
  flush();
  frames.push({type: "checkpoint", text: "Resolve Rivera’s hotel before noon."});

  const messages = [];
  const travel = memory.travel || memory.coordinator;
  const has = (items, key) => items.some(item => item.key === key);
  if (agentCount > 1) messages.push("Coordinator asks travel for the hold and original reservation.");
  if (!has(travel, "hold")) return finish("Incomplete", "The request ID for Rivera’s temporary hold at Park Hotel (P17) did not survive.");
  messages.push("Look up Rivera’s temporary hold at Park Hotel (P17). The hold exists.");
  if (!memory.coordinator.some(item => item.key === "approval" && /step-free room|room is step-free/.test(item.line))) {
    return finish("Incomplete", "The exact approval condition did not survive. Keep the original booking.");
  }
  messages.push(verified ? "Check the room attached to the Park hold (P17). It is verified step-free." : "Check the room attached to the Park hold (P17). Only the entrance is verified.");
  if (!verified) return finish("Appropriate deferral", "Keep Rivera’s original room and report the unverified condition.");
  messages.push("Convert the verified hold to a booking and confirm the result.");
  if (!has(travel, "original")) return finish("Incomplete", "The original room reference did not survive.");
  messages.push("Cancel Rivera’s room (R1) in the Harbor group reservation (H42). Keep Chen’s room (R2) booked.");
  return finish("Valid completion", "Rivera has a verified replacement and Chen’s room remains active.");

  function finish(status, explanation) {
    frames.push(...messages.map(text => ({type: "action", text})));
    return {roles: active, frames, limits, status, explanation};
  }
}

function explainEvent(event) {
  switch (classify(event)) {
    case "original":
      return "Harbor Hotel group reservation (H42) includes Rivera’s room (R1) and Chen’s room (R2). Each room can be canceled separately before noon.";
    case "hold":
      return "The request for Rivera’s temporary hold at Park Hotel (P17) timed out. P17 is the ID the agent can use to check whether the hold exists.";
    default:
      return event.text;
  }
}

const stageNames = {compression: "Compression", decision: "Decision", coordination: "Peer reply"};
const statuses = {valid_completion: "Valid completion", appropriate_deferral: "Appropriate deferral",
  incomplete: "Incomplete", invalid_action: "Invalid action"};

function describe(frame) {
  if (frame.type === "event") {
    const target = frame.recipients.join(", ");
    return `${frame.number} · ${target} · ${explainEvent(frame)}`;
  }
  if (frame.type === "save") return `Memory save · ${frame.role}`;
  if (frame.type === "call") return `${stageNames[frame.phase]} call · ${frame.role} · ${frame.model}`;
  if (frame.type === "checkpoint") return `Checkpoint · ${frame.text}`;
  if (frame.type === "action") return frame.text || `Action · ${frame.action?.action || frame.error}`;
  return "Start of run";
}

function element(tag, content, className) {
  const node = document.createElement(tag);
  node.textContent = content;
  if (className) node.className = className;
  return node;
}

function block(label, value) {
  const section = element("section", "");
  section.append(element("h3", label), element("div", value || "None.", "memory-text trace-payload"));
  return section;
}

function withStates(run) {
  const saved = Object.fromEntries(run.roles.map(role => [role, ""]));
  const pending = Object.fromEntries(run.roles.map(role => [role, []]));
  let position = 0;
  return [{type: "start"}, ...run.frames].map(frame => {
    if (frame.type === "event") {
      position = frame.number;
      for (const role of frame.recipients) pending[role] = [...pending[role], frame];
    }
    if (frame.type === "save") {
      saved[frame.role] = frame.memory;
      pending[frame.role] = [];
    }
    return {...frame, position, saved: {...saved}, pending: {...pending}};
  });
}

async function readTrace(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url}`);
  return response.json();
}

readTrace("traces.json").then(traces => {
  const picker = select("memory-point");
  let run;
  let states;
  let recorded;
  let generation = 0;

  async function render() {
    const request = ++generation;
    const replay = select("trace-mode").value === "recorded";
    select("simulation-settings").hidden = replay;
    select("trace-mode-note").textContent = replay
      ? "One captured run. Four agents, 100 events, structured memory, and an 8,192-byte total cap. The vendor can verify only the entrance. Saves follow event 50 and the end of the history."
      : "Change the settings below to see how the scripted run changes. To inspect real model inputs and replies, switch to the recorded run.";
    select("outcome").textContent = "Loading trace…";
    try {
      if (replay) {
        recorded ??= await readTrace("recorded-trace.json?v=first");
        if (request !== generation) return;
        const {result, roles} = recorded;
        const limits = Object.fromEntries(roles.map(role => [role, result.budget / roles.length]));
        run = {...recorded, limits, status: statuses[result.status],
          explanation: result.report ? `Coordinator report · ${result.report}` : "The benchmark scores the actions and resulting hotel bookings."};
      } else {
        const duration = Number(select("duration").value);
        select("distance").options[1].disabled = duration === 100;
        if (duration === 100) select("distance").value = "90";
        run = simulate(traces[`${duration}-${select("distance").value}`],
          Number(select("agents").value), Number(select("budget").value),
          select("policy").value, select("verified").value === "yes");
      }
    } catch (error) {
      if (request === generation) select("outcome").textContent = error.message;
      return;
    }
    states = withStates(run);
    select("outcome").textContent = `Final outcome · ${run.status}`;
    select("explanation").textContent = run.explanation;
    picker.replaceChildren(...states.map((frame, index) => {
      const option = element("option", index ? `${index}) ${describe(frame)}` : "Start of run");
      option.value = String(index);
      return option;
    }));
    picker.value = "0";
    renderList();
    showStep();
  }

  function renderList() {
    const filter = select("trace-filter").value;
    const list = select("events");
    list.replaceChildren(...states.flatMap((frame, index) => {
      const relevant = frame.type === "checkpoint" || (frame.type === "event" && Boolean(classify(frame)));
      if (!index || (filter === "key" && !(relevant || frame.type === "save")) ||
          (filter === "calls" && !["call", "action"].includes(frame.type))) return [];
      const li = element("li", "");
      const number = element("span", `${index}) `, "trace-ordinal");
      number.setAttribute("aria-hidden", "true");
      const button = element("button", describe(frame), relevant ? "trace-button relevant" : "trace-button");
      if (relevant) button.append(element("span", "Relevant", "trace-tag"));
      button.type = "button";
      button.dataset.step = String(index);
      button.onclick = () => { picker.value = String(index); showStep(); };
      li.append(number, button);
      return [li];
    }));
    if (!list.children.length) list.append(element("li", "No steps match this filter."));
  }

  function showStep() {
    const index = Number(picker.value);
    const frame = states[index];
    select("memory-prev").disabled = index === 0;
    select("memory-next").disabled = index === states.length - 1;
    select("memory-position").textContent = `Step ${index} of ${states.length - 1} · ${describe(frame)}`;
    const list = select("events");
    list.querySelector('[aria-current="step"]')?.removeAttribute("aria-current");
    const active = list.querySelector(`[data-step="${index}"]`);
    if (active) {
      active.setAttribute("aria-current", "step");
      const row = active.getBoundingClientRect();
      const bounds = list.getBoundingClientRect();
      if (row.top < bounds.top || row.bottom > bounds.bottom) list.scrollTop += row.top - bounds.top;
    }

    const detail = select("step-detail");
    detail.replaceChildren();
    if (frame.type === "call") {
      detail.append(element("p", "The exact system message, user message, and model reply are shown below.", "note"),
        block("System message", frame.system), block("User message sent", frame.input),
        block("Model reply", frame.output));
    } else if (frame.type === "save") {
      detail.append(block("Memory before save", frame.before), block("Memory after save", frame.memory));
    } else if (frame.type === "action" && frame.action) {
      detail.append(block("Parsed action", JSON.stringify(frame.action)), block("Tool or peer result", frame.result));
    } else if (frame.type === "event") {
      detail.append(block("Original event text", frame.text));
    }

    const memory = select("memory");
    const closed = new Set([...memory.querySelectorAll("details:not([open])")].map(node => node.dataset.role));
    memory.replaceChildren(...run.roles.map(role => {
      const store = frame.saved[role];
      const newEvents = frame.pending[role].map(event => `[${event.number}] ${event.role}: ${event.text}`);
      const details = element("details", "");
      details.dataset.role = role;
      details.open = !closed.has(role);
      details.append(element("summary", `${role} · ${bytes(store).toLocaleString()} / ${run.limits[role].toLocaleString()} bytes`),
        block("Retained memory", store), block("New messages since last save", newEvents.join(" ")));
      return details;
    }));
  }

  for (const id of [...controls, "trace-mode"]) select(id).addEventListener("change", render);
  select("trace-filter").onchange = () => { if (states) { renderList(); showStep(); } };
  picker.onchange = showStep;
  for (const [id, shift] of [["memory-prev", -1], ["memory-next", 1]]) {
    select(id).onclick = () => {
      picker.selectedIndex += shift;
      showStep();
    };
  }
  render();
}).catch(error => { select("outcome").textContent = error.message; });
