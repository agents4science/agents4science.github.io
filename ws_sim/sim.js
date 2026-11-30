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
  const snapshots = [];
  function capture(point) {
    const incoming = Object.fromEntries(active.map(role => [role, [...queue[role]]]));
    snapshots.push({point, memory: {...memory}, incoming});
  }
  function flush() {
    for (const role of active) {
      memory[role] = compress(memory[role], queue[role], limits[role], policy);
      queue[role] = [];
    }
  }
  capture(0);
  for (const event of events) {
    const role = agentCount === 1 ? active[0] : event.role;
    const item = {...event, key: classify(event)};
    if (policy === "recent") item.line = `[${String(event.number).padStart(4, "0")}] ${event.role}: ${event.text}`;
    queue[role].push(item);
    if (event.number % 20 === 0) flush();
    capture(event.number);
  }
  flush();
  capture(events.length + 1);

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
    return {status, explanation, messages, snapshots, limits};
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

function items(id, values) {
  select(id).replaceChildren(...values.map((value, index) => {
    const li = document.createElement("li");
    if (id === "events") {
      const number = document.createElement("span");
      number.textContent = `${index + 1}) `;
      number.setAttribute("aria-hidden", "true");
      const message = document.createElement("span");
      message.textContent = value;
      li.append(number, message);
    } else {
      li.textContent = value;
    }
    return li;
  }));
}

fetch("traces.json").then(response => {
  if (!response.ok) throw new Error("Could not load traces");
  return response.json();
}).then(traces => {
  function render() {
    const duration = Number(select("duration").value);
    select("distance").options[1].disabled = duration === 100;
    if (duration === 100) select("distance").value = "90";
    const events = traces[`${duration}-${select("distance").value}`];
    const result = simulate(events, Number(select("agents").value), Number(select("budget").value),
      select("policy").value, select("verified").value === "yes");
    select("outcome").textContent = result.status;
    select("explanation").textContent = result.explanation;
    items("actions", result.messages);
    items("events", [...events.filter(classify).map(event => `${event.number} · ${event.role} · ${explainEvent(event)}`),
      `${duration} · Coordinator · Resolve Rivera’s hotel before noon.`]);
    const picker = select("memory-point");
    const selectedPoint = picker.value;
    picker.replaceChildren(...result.snapshots.map((snapshot, index) => {
      const option = document.createElement("option");
      option.value = index === result.snapshots.length - 1 ? "final" : String(snapshot.point);
      option.textContent = option.value === "final" ? `Event ${snapshot.point} · Before the decision`
        : snapshot.point === 0 ? "Start of run"
        : `After event ${snapshot.point}${snapshot.point % 20 === 0 ? " · Memory saved" : ""}`;
      return option;
    }));
    picker.value = [...picker.options].some(option => option.value === selectedPoint) ? selectedPoint : "final";
    picker.onchange = () => showMemory(result);
    for (const [id, shift] of [["memory-prev", -1], ["memory-next", 1]]) {
      select(id).onclick = () => {
        picker.selectedIndex += shift;
        showMemory(result);
      };
    }
    showMemory(result);
  }

  function showMemory(result) {
    const picker = select("memory-point");
    const snapshot = result.snapshots[picker.selectedIndex];
    select("memory-prev").disabled = picker.selectedIndex === 0;
    select("memory-next").disabled = picker.selectedIndex === result.snapshots.length - 1;
    select("memory-position").textContent = picker.value === "final"
      ? "This snapshot supplies the memory for the checkpoint actions."
      : "You’re viewing earlier memory. The outcome and actions still show the final decision.";
    const closed = new Set([...select("memory").querySelectorAll("details:not([open])")]
      .map(details => details.dataset.role));
    select("memory").replaceChildren(...Object.entries(snapshot.memory).map(([role, entries]) => {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      const text = document.createElement("div");
      const value = entries.map(entry => entry.line).join("\n");
      summary.textContent = `${role} · ${bytes(value).toLocaleString()} / ${result.limits[role].toLocaleString()} bytes`;
      text.className = "memory-text";
      text.textContent = entries.map(entry => entry.line.trim()).join(" ") || "No retained records.";
      details.dataset.role = role;
      details.open = !closed.has(role);
      const saved = document.createElement("h3");
      saved.textContent = "Retained memory";
      const pending = document.createElement("h3");
      pending.textContent = "New messages since last save";
      const newMessages = document.createElement("div");
      newMessages.className = "memory-text";
      newMessages.textContent = snapshot.incoming[role]
        .map(event => `[${event.number}] ${event.role}: ${event.text}`).join(" ") || "No new messages.";
      details.append(summary, saved, text, pending, newMessages);
      return details;
    }));
  }
  for (const id of controls) select(id).addEventListener("change", render);
  render();
}).catch(error => { select("outcome").textContent = error.message; });
