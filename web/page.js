// The front page: the demo, or with ?own the dashboard of a running service. Both show the same status.
const $ = (id) => document.getElementById(id);
const own = new URLSearchParams(location.search).has("own");
const inBrowser = document.body.dataset.runs === "browser"; // the public page has no server: see in-browser.js
const PACE = 350; // ms between batches while playing
const ESTIMATE_ERROR = 0.02; // the estimate of right answers is typically this far off (eval/right.py)
const LIMIT_ROOM = 1.5; // the chart is at least this many times as high as the alert line

let state = null;
let copy = null; // the demo copy's id
let playing = null; // "old", "new" or null
let newSince = null; // the article where newer news began
let busy = false;

const names = { classic: "the 2004 model", recent: "the newer model" };
const nameOf = (model) => (own ? model : names[model] ?? model);
const start = (text) => text[0].toUpperCase() + text.slice(1);
const whole = (share) => `${Math.round(share * 100)}%`;
const count = (n, one, many = `${one}s`) => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function call(method, path, body) {
  const headers = { "Content-Type": "application/json" };
  if (own) headers.Authorization = `Bearer ${sessionStorage.getItem("key")}`;
  const reply = await fetch(path, { method, headers, body: body && JSON.stringify(body) }).catch(() => {
    throw new Error("Can't reach the server. Check your connection and try again.");
  });
  const data = reply.status === 204 ? null : await reply.json().catch(() => null);
  if (!reply.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : `The server answered with an error (${reply.status}).`;
    throw Object.assign(new Error(detail), { status: reply.status });
  }
  return data;
}

let thread = null;
const waiting = new Map();

function openThread() {
  thread = new Worker(new URL("in-browser.js", import.meta.url), { type: "module" });
  const fail = () => {
    thread?.terminate();
    thread = null; // the next try starts from scratch
    for (const { no } of waiting.values()) {
      no(new Error("Your browser couldn't start or run the demo. Check your connection, or try a newer browser."));
    }
    waiting.clear();
  };
  thread.onerror = fail;
  thread.onmessage = ({ data }) => {
    if (data.failed) return fail();
    const { yes, no } = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.reply.problem) no(new Error(data.reply.problem));
    else yes(data.reply);
  };
}

let asked = 0;
function demo(action, news = null) {
  if (!inBrowser) return call("POST", action === "start" ? "demo" : `demo/${copy}/${action}`, news && { news });
  if (!thread) openThread();
  return new Promise((yes, no) => {
    waiting.set(++asked, { yes, no });
    thread.postMessage({ id: asked, action, news });
  });
}

function complain(error) {
  $("problem").hidden = !error;
  $("problem").textContent = error?.message ?? "";
}

// --- what to say, and which buttons to offer

const openAlert = (kind) => state.alerts.find((a) => !a.closed_at && (!kind || a.kind === kind));

function scene() {
  const { live, trial, history } = state;
  const candidate = trial && nameOf(trial.model);
  const newer = { text: "Send newer articles", play: "new" };
  const older = { text: "Send more from 2004", play: "old" };
  const back = { text: `Go back to ${nameOf(history.find((h) => h.model !== live.model)?.model ?? "")}`, act: "rollback" };
  if (trial) {
    const score = `Where only one of them was right, ${candidate} leads ${trial.wins} to ${trial.losses}`;
    if (trial.verdict === "better") {
      return { mood: "trial", headline: `${start(candidate)} is better`, buttons: [{ text: "Make it live", act: "switch" }],
        detail: `Where only one of them was right, it won ${trial.wins} to ${trial.losses}. An equally good model would `
          + "get this far in at most 1 trial of 20." };
    }
    if (trial.verdict === "worse") {
      return { mood: "trial", headline: `${start(candidate)} is worse`, buttons: [],
        detail: `Where only one of them was right, it lost ${trial.wins} to ${trial.losses}. The live model stays.` };
    }
    return { mood: "trial", headline: "Two models are reading the same articles", buttons: [newer, older],
      detail: trial.wins > trial.losses ? `${score}. That isn't proof yet. Users still get answers from ${nameOf(live.model)} only.`
        : `Users still get answers from ${nameOf(live.model)} only. There is no clear winner yet.` };
  }
  const alert = openAlert("news") ?? openAlert();
  if (alert) {
    const after = !own && newSince && alert.article >= newSince
      ? `The alert went off after ${count(alert.article - newSince + 1, "newer article")}. ` : "";
    const { probably_right: now, usually_right: usual } = live;
    const quality = !now || !usual ? "Its answers may be getting worse."
      : now < usual - ESTIMATE_ERROR ? `Probably only ${whole(now)} of its latest answers are right, against ${whole(usual)} usually.`
        : `So far its answers seem about as good as usual: probably ${whole(now)} are right.`;
    return { mood: "alarm", headline: alert.kind === "news" ? "The news has changed" : "The mix of topics has changed",
      detail: alert.kind === "news"
        ? `${after}The latest ones no longer look like those ${nameOf(live.model)} was checked on. ${quality}`
        : `${after}The model is sorting articles into different topics than usual. That can be a busy week for one topic, `
          + "or a model going wrong.",
      buttons: own || live.model === "recent" ? [] : [{ text: "Try out a newer model", act: "trial" }, { ...newer }] };
  }
  if (!own && live.model === "recent") {
    return { mood: "renewed", headline: "The newer model is live", buttons: [newer, back],
      detail: "From now on, articles are compared with the ones it won on. If the news changes again, the alert goes off again." };
  }
  if (own) {
    return { mood: "calm", headline: "All quiet", buttons: [],
      detail: `The articles look like the ones ${live.model} was checked on (${live.compared_with}).` };
  }
  if (newSince) {
    return { mood: "calm", headline: "Newer articles are coming in", buttons: [newer, older],
      detail: "Each check looks at the last 200 articles and at a longer stretch. Both lines climb as newer ones come in." };
  }
  return { mood: "calm", headline: "A news model trained in 2004 is reading the news", buttons: [newer, older],
    detail: "So far the articles are from 2004 too, and all is quiet. Send it newer ones, from 2011 to 2026, and watch the line." };
}

function showButtons(buttons) {
  const box = $("buttons");
  const focused = document.activeElement?.dataset?.id;
  // The demo's buttons. Your own service has others, from ownButtons().
  box.replaceChildren(...(own ? [] : buttons).map((b, i) => {
    const on = b.play && playing === b.play;
    const node = el("button", { textContent: on ? "Pause" : b.text, className: i === 0 ? "main" : "" });
    node.dataset.id = b.play ?? b.act;
    node.disabled = b.play ? state.left[b.play] === 0 : busy;
    node.onclick = () => (b.play ? toggle(b.play) : act(b.act));
    return node;
  }));
  if (!own) box.append(el("button", { textContent: "Start over", className: "plain", onclick: begin }));
  else box.append(...ownButtons());
  if (focused) box.querySelector(`[data-id="${focused}"]`)?.focus();
}

// --- the chart

function draw() {
  const svg = $("plot");
  const { checks, limits, live } = state;
  const width = svg.clientWidth, height = svg.clientHeight, floor = height - 26;
  const edge = parseFloat(getComputedStyle(document.querySelector("main")).paddingLeft);
  const first = checks[0]?.article ?? 0, last = Math.max(checks.at(-1)?.article ?? 0, first + 400);
  // Both looks have a limit of their own, so each is drawn as a share of it: they cross the same line.
  const looks = { news: "trace", news_long: "trace long" };
  const share = (c, look) => (c[look] ?? 0) / limits[look];
  const top = Math.max(LIMIT_ROOM, ...checks.flatMap((c) => Object.keys(looks).map((look) => share(c, look)))) * 1.08;
  const x = (a) => edge + ((a - first) / (last - first)) * (width - 2 * edge);
  const y = (v) => floor - (v / top) * (floor - 18);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const shape = (tag, attributes, text) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
    if (text) node.textContent = text;
    return node;
  };
  const parts = [shape("line", { class: "limit", x1: 0, x2: width, y1: y(1), y2: y(1) }),
    shape("text", { x: width - edge, y: y(1) - 8, "text-anchor": "end" }, "Alert above this line")];
  const notes = [];
  if (!own && newSince && newSince >= first) notes.push([newSince, "Newer articles start"]);
  const switched = checks.find((c, i) => i && c.deployment !== checks[i - 1].deployment);
  if (switched) notes.push([switched.article, `${start(nameOf(live.model))} takes over`]);
  notes.forEach(([article, text], i) => {
    if (article > last) return;
    const right = x(article) > width * 0.6;
    parts.push(shape("line", { class: "mark", x1: x(article), x2: x(article), y1: 0, y2: floor }),
      shape("text", { x: x(article) + (right ? -6 : 6), y: i ? 12 : height - 6, "text-anchor": right ? "end" : "start" }, text));
  });
  for (const id of new Set(checks.map((c) => c.deployment))) { // a new model starts a new line: it has its own "ordinary"
    const line = checks.filter((c) => c.deployment === id);
    for (const [look, style] of Object.entries(looks)) {
      parts.push(shape("polyline", { class: style, points: line.map((c) => `${x(c.article)},${y(share(c, look))}`).join(" ") }));
    }
  }
  for (const a of state.alerts.filter((a) => a.kind === "news" && a.article >= first)) {
    parts.push(shape("circle", { class: "over", r: 7, cx: x(a.article), cy: y(a.value / a.limit) }));
  }
  svg.replaceChildren(...parts);
  svg.onpointermove = (event) => {
    if (!checks.length) return;
    const at = event.clientX - svg.getBoundingClientRect().left;
    const near = checks.reduce((a, b) => (Math.abs(x(b.article) - at) < Math.abs(x(a.article) - at) ? b : a));
    $("tip").hidden = false;
    $("tip").textContent = `Article ${near.article}\nLast 200: ${near.news.toFixed(2)}, alert at ${limits.news}\n`
      + `Last 2,000: ${(near.news_long ?? 0).toFixed(2)}, alert at ${limits.news_long}`;
    $("tip").style.left = `${Math.min(Math.max(x(near.article) - 90, 8), width - $("tip").offsetWidth - 8)}px`;
  };
  svg.onpointerleave = () => { $("tip").hidden = true; };
  $("numbers").replaceChildren(...checks.toReversed().map((c) => el("tr", {}, el("td", { textContent: c.article }),
    el("td", { textContent: c.news.toFixed(2) }),
    el("td", { textContent: c.news_long?.toFixed(2) ?? "" }), el("td", { textContent: c.topics.toFixed(1) }))));
}

// --- the rest of the page

function bar(share, proof = false) {
  const node = el("div", { className: proof ? "bar proof" : "bar" }, el("i"));
  node.firstChild.style.width = `${Math.min(100, Math.max(0, share * 100))}%`;
  return node;
}

function showScore() {
  const { live, trial } = state;
  const percent = (right, of) => `${((100 * right) / of).toFixed(1)}%`;
  const box = $("score");
  box.replaceChildren();
  const card = (name, right, of, note) => el("div", { className: "model" }, el("b", { textContent: start(name) }),
    of ? bar(right / of) : "", el("div", { textContent: of ? `${percent(right, of)} right of ${count(of, "reviewed article")}${note}` : "Nothing reviewed yet" }));
  if (trial) {
    box.append(card(nameOf(live.model), trial.live_right, trial.reviewed, ", live"),
      card(nameOf(trial.model), trial.candidate_right, trial.reviewed, ", on trial"),
      el("div", { className: "model" }, el("b", { textContent: "Proof that one is better" }),
        bar(Math.log(Math.max(1, trial.evidence)) / Math.log(trial.evidence_needed), true),
        el("div", { textContent: `${trial.evidence >= 100 ? "Over 100" : trial.evidence.toFixed(1)} to 1. It takes ${trial.evidence_needed} to 1 to decide.` })));
  } else {
    const range = live.right_range;
    box.append(card(nameOf(live.model), live.right, live.reviewed, ", live"));
    if (range) box.append(el("p", { textContent: `Judging by these, its true share is between ${Math.round(range[0] * 100)}% and ${Math.round(range[1] * 100)}%.` }));
    if (live.probably_right) {
      box.append(el("p", { textContent: `Before any review: probably ${whole(live.probably_right)} of the last ${state.limits.window} answers are right, `
        + `judging by how sure the model is and how familiar the articles are.${live.usually_right ? ` Usually it is ${whole(live.usually_right)}.` : ""}` }));
    }
    if (own) box.append(el("p", { textContent: `${count(live.articles, "article")} answered. Users reported ${count(live.reported_wrong, "wrong answer")}.` }));
  }
}

function showLog() {
  const events = state.history.map((h) => ({ at: h.since, text: `${start(nameOf(h.model))} went live: ${h.reason}` }));
  for (const a of state.alerts) {
    events.push({ at: a.opened_at, text: `Alert at article ${a.article}: ${a.kind === "news" ? "the news changed" : "the mix of topics changed"}` });
  }
  if (state.trial) events.push({ at: state.trial.since, text: `${start(nameOf(state.trial.model))} went on trial` });
  events.sort((a, b) => (a.at < b.at ? 1 : -1));
  $("log").replaceChildren(...events.slice(0, 8).map((e) => el("li", {
    textContent: own ? `${new Date(e.at).toLocaleString()}: ${e.text}` : e.text })));
}

function showLatest() {
  $("latest").replaceChildren(...state.latest.toReversed().slice(0, 9).map((a) => {
    const wrong = a.answer !== a.right;
    const answer = el("div", { className: "answer" }, el("span", { textContent: a.answer, className: wrong ? "wrong" : "" }));
    if (wrong) answer.append(el("span", { className: "right-topic", textContent: a.right }));
    const text = el(a.url ? "a" : "span", { className: "text", textContent: a.text.replaceAll("''", '"') });
    if (a.url) text.href = a.url;
    return el("li", {}, answer, el("div", {}, text), el("span", { textContent: a.year }));
  }));
}

function show() {
  const s = scene();
  document.body.dataset.mood = s.mood;
  if ($("headline").textContent !== s.headline) $("headline").textContent = s.headline;
  const usedUp = !own && state.left.new === 0 ? " You have sent every newer article. Start over to get them back." : "";
  if ($("detail").textContent !== s.detail + usedUp) $("detail").textContent = s.detail + usedUp;
  showButtons(s.buttons);
  draw();
  showScore();
  showLog();
  if (!own) showLatest();
}

// --- the demo

async function begin() {
  playing = null;
  newSince = null;
  complain(null);
  try {
    if (inBrowser) return await beginInBrowser();
    state = await demo("start");
    copy = state.id;
    show();
  } catch (error) {
    giveUp(error);
  }
}

// Starting Python takes a while. The first copy always opens on the same scene, so show that at once: whatever the
// visitor clicks meanwhile waits until the copy is there.
async function beginInBrowser() {
  const mine = copy = {}, first = !thread;
  const started = demo("start");
  const opening = first && await fetch("web/start.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  $("note").textContent = first ? "The service is still starting in your browser. That can take half a minute." : "Starting over.";
  $("note").hidden = false;
  if (opening && mine === copy) {
    state = opening;
    show();
  }
  const fresh = await started;
  if (mine !== copy) return;
  $("note").hidden = true;
  if (!opening) {
    state = fresh;
    show();
  }
}

function giveUp(error) {
  playing = null;
  $("note").hidden = true;
  complain(error);
  $("detail").textContent = "The demo couldn't start.";
  $("buttons").replaceChildren(el("button", { textContent: "Try again", className: "main", onclick: begin }));
}

async function toggle(kind) {
  const already = playing !== null;
  playing = playing === kind ? null : kind;
  show();
  if (already) return; // the loop below is running and will pick up the change
  while (playing) {
    const mine = copy, before = scene().headline;
    try {
      if (playing === "new") newSince ??= state.live.articles + 1;
      const next = await demo("play", playing);
      if (mine !== copy) return;
      const moment = (s) => `${s.alerts.filter((a) => !a.closed_at).length} ${s.trial?.verdict}`;
      const changed = moment(next) !== moment(state);
      state = next;
      if ((changed && scene().headline !== before && (openAlert() || state.trial)) || (playing && !state.left[playing])) playing = null;
      complain(null);
      show();
    } catch (error) {
      if (mine !== copy) return;
      if (inBrowser && !thread) return giveUp(error);
      playing = null;
      complain(error);
      show();
    }
    await new Promise((done) => setTimeout(done, PACE));
  }
  show();
}

async function act(what) {
  busy = true;
  playing = null;
  show();
  try {
    state = await demo(what);
    complain(null);
  } catch (error) {
    if (inBrowser && !thread) {
      busy = false;
      return giveUp(error);
    }
    complain(error);
  }
  busy = false;
  show();
}

// --- your own service

function ownButtons() {
  const does = (text, method, path, body, main) => el("button", { textContent: text, className: main ? "main" : "", onclick: async () => {
    try {
      await call(method, path, body);
      complain(null);
    } catch (error) {
      complain(error);
    }
    await refresh();
  } });
  const { trial, live, models, history } = state, alert = openAlert(), out = [];
  if (trial?.verdict === "better") out.push(does(`Make ${trial.model} live`, "POST", "v1/live", { model: trial.model, reason: "won its trial" }, true));
  if (trial) out.push(does("Stop the trial", "DELETE", "v1/trial"));
  else out.push(...models.filter((m) => m !== live.model).map((m) => does(`Try out ${m}`, "POST", "v1/trial", { model: m, look_back: 500 }, true)));
  if (alert) {
    out.push(does("Close the alert", "POST", `v1/alerts/${alert.id}/close`, { new_normal: false }),
      does("This is the new normal", "POST", `v1/alerts/${alert.id}/close`, { new_normal: true }));
  }
  const earlier = history.find((h) => h.model !== live.model);
  if (earlier) out.push(does(`Go back to ${earlier.model}`, "POST", "v1/live/rollback", { reason: "from the dashboard" }));
  return out;
}

async function refresh() {
  try {
    state = await call("GET", "v1/status");
    const queue = await call("GET", "v1/review");
    $("key-form").hidden = true;
    $("review").hidden = false;
    $("chart").hidden = $("doing").hidden = false;
    show();
    showQueue(queue);
    return true;
  } catch (error) {
    if (error.status === 401 || error.status === 403) {
      sessionStorage.removeItem("key");
      $("key-form").hidden = false;
      complain(new Error("That key doesn't work, or it isn't an admin key."));
    } else complain(error);
    return false;
  }
}

function showQueue({ articles, topics }) {
  const ids = articles.map((a) => a.id).join();
  if ($("queue").dataset.ids === ids && ids) return; // don't move the buttons under someone's cursor
  $("queue").dataset.ids = ids;
  $("queue").replaceChildren(...(articles.length ? articles.map((a) => {
    const send = async (topic) => {
      try {
        await call("POST", `v1/review/${a.id}`, { topic });
      } catch (error) {
        return complain(error);
      }
      await refresh();
    };
    return el("li", {}, a.text, el("div", { className: "choices" },
      ...topics.map((t) => el("button", { textContent: t, onclick: () => send(t) })),
      el("button", { textContent: "Can't tell", className: "plain", onclick: () => send(null) })));
  }) : [el("li", { textContent: "Nothing to review right now. New articles appear here by themselves." })]));
}

function beginOwn() {
  $("own").hidden = false;
  $("latest-box").hidden = $("about").hidden = $("chart").hidden = $("doing").hidden = true;
  $("headline").textContent = "Your service";
  $("detail").textContent = "Enter an admin key to see how the live model is doing.";
  $("key-form").onsubmit = async (event) => {
    event.preventDefault();
    sessionStorage.setItem("key", $("key").value.trim());
    $("key").value = "";
    await refresh();
  };
  if (sessionStorage.getItem("key")) refresh();
  setInterval(() => !document.hidden && sessionStorage.getItem("key") && refresh(), 5000);
}

addEventListener("resize", () => state && draw());
own ? beginOwn() : begin();
