const fs = require("fs");
const { JSDOM, VirtualConsole } = require("jsdom");

const path = process.argv[2];
const html = fs.readFileSync(path, "utf8");

const errors = [];
const vc = new VirtualConsole();
vc.on("error", (...args) => errors.push(args.join(" ")));
vc.on("jsdomError", e => errors.push("jsdomError: " + (e.stack || e.message)));

const ctxStub = new Proxy({}, {
  get(_t, prop) {
    if (prop === "canvas") return null;
    if (prop === "measureText") return () => ({width: 0});
    return () => undefined;
  },
  set() { return true; },
});

const dom = new JSDOM(html, {
  runScripts: "dangerously",
  pretendToBeVisual: true,
  virtualConsole: vc,
  beforeParse(window) {
    window.HTMLCanvasElement.prototype.getContext = () => ctxStub;
    window.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    };
  },
});

const w = dom.window;
const d = w.document;
const sleep = ms => new Promise(r => setTimeout(r, ms));

function check(name, cond, extra) {
  console.log((cond ? "PASS " : "FAIL ") + name + (extra ? "  " + extra : ""));
  if (!cond) process.exitCode = 1;
}

(async () => {
  await sleep(100);
  check("no runtime errors", errors.length === 0, errors.slice(0, 3).join(" | "));

  const payload = d.getElementById("trace-data").textContent;
  const DATA = JSON.parse(payload);
  const expectedRequests = (DATA.stats && DATA.stats.counts) ? DATA.stats.counts.REQUEST : 0;
  const expectedEvents = (DATA.stats && DATA.stats.eventTotal) || 0;
  const expectedSpans = (DATA.stats && DATA.stats.spanTotal) || 0;
  const expectedOpComm = (DATA.stats && DATA.stats.counts)
    ? DATA.stats.counts.OP + DATA.stats.counts.COMM : 0;

  const meta = d.getElementById("meta-label").textContent;
  const info = (DATA.meta && DATA.meta.simulation_info) || {};
  check("meta label", meta.includes(info.sys_arch || ""), meta);

  const stats = d.querySelectorAll("#stats .stat");
  check("overview cards", stats.length >= 8, "count=" + stats.length);

  const kindChips = d.querySelectorAll("#kind-chips .chip");
  check("kind chips", kindChips.length === 4, "count=" + kindChips.length);
  const laneChips = d.querySelectorAll("#lane-chips .chip");
  const laneSet = new Set();
  for (const sp of DATA.spans) {
    if (sp[0] !== 0) laneSet.add(sp[2] + ":" + sp[3]);
  }
  check("lane chips", laneChips.length === laneSet.size,
    Array.from(laneChips).map(c => c.textContent).join(","));

  const canvas = d.getElementById("timeline");
  check("canvas initialized", canvas.width > 0 && canvas.height > 0,
    canvas.width + "x" + canvas.height);

  // request tab
  d.querySelector('[data-tab="requests"]').click();
  await sleep(30);
  const reqRows = d.querySelectorAll("#requests-table tbody tr");
  check("requests table rows", reqRows.length === expectedRequests,
    "rows=" + reqRows.length + " expected=" + expectedRequests);
  if (reqRows.length > 0) {
    reqRows[0].click();
    await sleep(30);
    const detailsText = d.getElementById("details-body").textContent;
    check("request detail", detailsText.includes("request:"), detailsText.slice(0, 80));
  }

  // flame graph
  d.querySelector('[data-tab="flame"]').click();
  await sleep(30);
  const frows = d.querySelectorAll("#flame .frow");
  check("flame rows", frows.length > 0 || expectedOpComm === 0, "rows=" + frows.length);
  if (frows.length > 0) {
    const firstName = frows[0].querySelector(".fname").textContent;
    frows[0].click();
    await sleep(30);
    check("flame click filters timeline",
      d.querySelector('[data-tab="timeline"]').classList.contains("active") &&
      d.getElementById("search").value === firstName,
      firstName);
  }

  // events tab
  d.querySelector('[data-tab="events"]').click();
  await sleep(30);
  const evRows = d.querySelectorAll("#events-table tbody tr");
  const expectedPage = Math.min(200, expectedEvents);
  check("events table page", evRows.length === expectedPage,
    "rows=" + evRows.length + " expected=" + expectedPage);
  check("event chart canvas present",
    !!d.getElementById("event-chart") && d.getElementById("event-chart").width >= 100,
    "w=" + d.getElementById("event-chart").width);
  if (evRows.length > 0) {
    evRows[0].click();
    await sleep(30);
    const evDetails = d.getElementById("details-body").textContent;
    check("event detail", evDetails.includes("event_id"), evDetails.slice(0, 60));
    const ecType = d.getElementById("event-card-type").textContent;
    check("event card updates on row click", ecType !== "—", ecType);
    check("event log has chips", d.querySelectorAll("#event-log .log-chip").length > 0,
      "chips=" + d.querySelectorAll("#event-log .log-chip").length);
  }

  // step buttons drive the event card (skipped for empty traces)
  if (expectedEvents > 0) {
    const logBefore = d.querySelectorAll("#event-log .log-chip").length;
    d.getElementById("step-next").click();
    await sleep(30);
    check("step-next updates event card",
      d.getElementById("event-card-type").textContent !== "—");
    check("step-next appends log", d.querySelectorAll("#event-log .log-chip").length >= logBefore,
      d.querySelectorAll("#event-log .log-chip").length + " >= " + logBefore);
  } else {
    check("step-next updates event card (empty trace skipped)", true);
    check("step-next appends log (empty trace skipped)", true);
  }

  // playback
  const playBtn = d.getElementById("play-btn");
  const rangeMs = (DATA.stats.maxTsMs || 0) - (DATA.stats.minTsMs || 0);
  if (rangeMs >= 1) {
    playBtn.click();
    await sleep(350);
    const playing = playBtn.textContent.includes("暂停");
    playBtn.click();
    check("play toggles", playing);
    check("playback feeds event card/log",
      d.querySelectorAll("#event-log .log-chip").length > 0);

    const scrub = d.getElementById("scrubber");
    const t0 = d.getElementById("time-label").textContent;
    scrub.value = "50";
    scrub.dispatchEvent(new w.Event("input", {bubbles: true}));
    await sleep(30);
    const t1 = d.getElementById("time-label").textContent;
    check("scrubber updates time", t0 !== t1, t0 + " -> " + t1);
  } else {
    check("play toggles (empty trace skipped)", true);
    check("scrubber updates time (empty trace skipped)", true);
  }

  // timeline tab still functional after switch back
  d.querySelector('[data-tab="timeline"]').click();
  await sleep(50);
  check("timeline visible after switch",
    d.getElementById("timeline-wrap").style.display === "block");
  // tab visibility regression: events tab must be hidden while timeline shows
  const eventsTabEl = d.getElementById("events-tab");
  const timelineWrapEl = d.getElementById("timeline-wrap");
  check("events hidden on timeline tab",
    w.getComputedStyle(eventsTabEl).display === "none",
    "display=" + w.getComputedStyle(eventsTabEl).display);
  check("timeline block on timeline tab",
    w.getComputedStyle(timelineWrapEl).display === "block",
    "display=" + w.getComputedStyle(timelineWrapEl).display);
  d.querySelector('[data-tab="events"]').click();
  await sleep(30);
  check("timeline hidden on events tab",
    w.getComputedStyle(timelineWrapEl).display === "none",
    "display=" + w.getComputedStyle(timelineWrapEl).display);
  check("events flex on events tab",
    w.getComputedStyle(eventsTabEl).display === "flex",
    "display=" + w.getComputedStyle(eventsTabEl).display);
  d.querySelector('[data-tab="timeline"]').click();

  // overview charts
  d.querySelector('[data-tab="overview"]').click();
  await sleep(50);
  const charts = d.getElementById("charts");
  check("overview charts canvas", charts && charts.width >= 100, "w=" + (charts && charts.width));
  check("overview stats still render", d.querySelectorAll("#stats .stat").length >= 8);
  d.querySelector('[data-tab="timeline"]').click();

  // request span chain drill-down
  d.querySelector('[data-tab="requests"]').click();
  await sleep(30);
  if (d.querySelectorAll("#requests-table tbody tr").length > 0) {
    d.querySelector("#requests-table tbody tr").click();
    await sleep(30);
    const chainText = d.getElementById("details-body").textContent;
    check("request span chain", chainText.includes("span 链"), chainText.slice(0, 60));
  }
  d.querySelector('[data-tab="timeline"]').click();

  // focus / reset buttons exist and do not throw
  d.getElementById("btn-focus").click();
  d.getElementById("btn-reset").click();
  await sleep(30);
  check("focus/reset buttons", true);

  console.log("DONE");
})().catch(e => {
  console.error("SCRIPT FAIL:", e);
  process.exit(1);
});
