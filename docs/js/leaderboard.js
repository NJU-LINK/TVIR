// Use classic scripts so the leaderboard also works when index.html is opened locally.
(() => {
  const board = document.querySelector("#leaderboard");
  const table = board.querySelector("table");
  const results = [...paperResults, ...communityResults];
  const groups = [
    { title: "Aggregate", style: "aggregate", keys: ["Overall", "TA", "VA"] },
    { title: "Textual Assessment", style: "textual", keys: ["CS", "IA", "WQ", "ADB", "FLC"] },
    { title: "Visual Assessment", style: "visual", keys: ["FQ", "MC", "FCQ", "FCI", "CSC"] },
  ];
  const metrics = groups.flatMap((group) => group.keys);
  const metricClasses = {};
  for (const { style, keys } of groups) {
    keys.forEach((key, index) => {
      metricClasses[key] = index === 0 ? style + " group-start" : style;
    });
  }
  const names = { TA: "Textual Assessment", VA: "Visual Assessment" };
  document.querySelectorAll(".metric-list li").forEach((item) => {
    const [key, label] = item.textContent.split(" - ");
    names[key] = label;
  });

  let sortKey = "Overall";
  let descending = true;
  document.querySelector("#system-count").textContent = results.length;

  function append(parent, tag, value, className) {
    const element = document.createElement(tag);
    element.textContent = value;
    if (className) element.className = className;
    parent.append(element);
    return element;
  }

  function compare(a, b) {
    const x = a.scores[sortKey];
    const y = b.scores[sortKey];
    if (x == null || y == null) return Number(x == null) - Number(y == null);
    return descending ? y - x : x - y;
  }

  function buildHeader() {
    const top = table.tHead.insertRow();
    const bottom = table.tHead.insertRow();
    for (const title of ["Rank", "System"]) {
      const cell = append(top, "th", title, title.toLowerCase());
      cell.scope = "col";
      cell.rowSpan = 2;
    }
    for (const { title, style, keys } of groups) {
      const label = append(top, "th", title, style + " group-start");
      label.colSpan = keys.length;
      label.scope = "colgroup";
      for (const key of keys) {
        const cell = append(bottom, "th", "", metricClasses[key]);
        cell.scope = "col";
        const button = append(cell, "button", key);
        button.title = "Sort by " + (names[key] || key);
        button.dataset.metric = key;
        if (key === sortKey) cell.setAttribute("aria-sort", "descending");
      }
    }
  }

  function externalLink(parent, label, url, className) {
    const link = append(parent, "a", label, className);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.setAttribute("aria-label", label + " (opens in a new tab)");
    append(link, "span", "\u00a0↗", "external-arrow").setAttribute("aria-hidden", "true");
  }

  function addSystem(row, entry) {
    const system = append(row, "th", "", "system");
    system.scope = "row";
    const links = entry.links || {};
    const available = ["Website", "Code", "Paper"].filter((key) => /^https?:\/\//i.test(links[key]));
    const [primary, ...others] = available;
    if (primary) {
      externalLink(system, entry.system, links[primary], "system-link");
    } else {
      system.textContent = entry.system;
    }
    if (entry.source === "community") {
      const age = Date.now() - Date.parse(entry.date);
      if (age >= 0 && age < 30 * 86400000) append(system, "span", "NEW", "new-entry");
      const month = entry.date.slice(0, 7).replace("-", ".");
      const description = [entry.organization, month].filter(Boolean).join(" · ");
      const meta = append(system, "small", description, "compact-meta");
      for (const key of others) {
        if (links[key] !== links[primary]) externalLink(meta, key, links[key]);
      }
    }
  }

  // Ranks always run from best to worst, even when displaying scores in reverse.
  const standings = {};
  for (const key of metrics) {
    const values = results.map((entry) => entry.scores[key])
      .filter(Number.isFinite).sort((a, b) => b - a);
    const ranks = new Map();
    values.forEach((value, index) => {
      // Equal scores share the first position they occupy (1, 2, 2, 4).
      if (!ranks.has(value)) ranks.set(value, index + 1);
    });
    const [best, second] = ranks.keys();
    standings[key] = { ranks, best, second };
  }

  function render() {
    const { ranks } = standings[sortKey];
    const rows = [...results].sort(compare);
    const body = table.tBodies[0];
    body.replaceChildren();
    for (const entry of rows) {
      const row = body.insertRow();
      const rank = append(row, "td", "", "rank");
      const position = ranks.get(entry.scores[sortKey]);
      append(rank, "span", position ?? "—", position <= 3 ? "top-rank" : "");
      addSystem(row, entry);
      for (const key of metrics) {
        const score = entry.scores[key];
        const cell = append(row, "td", score == null ? "—" : score.toFixed(2), metricClasses[key]);
        if (key === sortKey) cell.classList.add("active-metric");
        if (score == null) continue;
        const { best, second } = standings[key];
        if (score === best) cell.classList.add("best");
        if (score === second) cell.classList.add("second");
      }
    }
  }

  buildHeader();
  table.tHead.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    const key = button.dataset.metric;
    descending = key === sortKey ? !descending : true;
    sortKey = key;
    table.tHead.querySelector("[aria-sort]").removeAttribute("aria-sort");
    button.parentElement.setAttribute("aria-sort", descending ? "descending" : "ascending");
    render();
  });
  board.querySelector("#submit-results").addEventListener("click", () => {
    board.querySelector("dialog").showModal();
  });
  render();
})();
