const qEl = document.getElementById("q");
const runBtn = document.getElementById("run");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const routingEl = document.getElementById("routing");
const noteEl = document.getElementById("note");
const latencyEl = document.getElementById("latency");
const parsedEl = document.getElementById("parsed");
const evidenceEl = document.getElementById("evidence");
const pathsCard = document.getElementById("paths-card");
const pathsEl = document.getElementById("paths");

async function runQuery() {
  const question = qEl.value.trim();
  if (!question) return;

  runBtn.disabled = true;
  statusEl.textContent = "Running...";
  resultEl.classList.add("hidden");

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) {
      statusEl.textContent = "Error: " + (data.error || res.status);
      return;
    }
    render(data);
    statusEl.textContent = "";
  } catch (err) {
    statusEl.textContent = "Error: " + err;
  } finally {
    runBtn.disabled = false;
  }
}

function render(data) {
  resultEl.classList.remove("hidden");
  routingEl.textContent = data.routing;
  noteEl.textContent = data.note;
  latencyEl.textContent = data.latency_ms;

  const p = data.parsed;
  parsedEl.innerHTML = `
    <p><strong>Seed entities:</strong> ${p.seed_entities.join(", ") || "—"}</p>
    <p><strong>Target types:</strong> ${p.target_types.join(", ") || "—"}</p>
    <p><strong>Adjective ops:</strong> ${
      p.adjective_ops.length ? p.adjective_ops.map((o) => o.join(" → ")).join(", ") : "—"
    }</p>
    <p><strong>Constraints:</strong></p>
    ${
      p.constraints.length
        ? `<table><thead><tr><th>field</th><th>op</th><th>value</th></tr></thead><tbody>
            ${p.constraints
              .map(
                (c) =>
                  `<tr><td>${c.field}</td><td>${c.operator}</td><td>${c.value ?? c.reference ?? ""}</td></tr>`
              )
              .join("")}
          </tbody></table>`
        : "<p>—</p>"
    }
  `;

  evidenceEl.textContent = data.evidence_text || "(empty)";

  if (data.routing === "qcmhbs_beam_search" && data.paths.length) {
    pathsCard.classList.remove("hidden");
    pathsEl.innerHTML = data.paths
      .map(
        (path, i) => `
      <div class="path-block">
        <h3>Path ${i + 1} — score ${path.path_score} (${path.hops} hops)</h3>
        <p>${path.nodes.join(" → ")}</p>
        ${path.edges
          .map(
            (e) => `
          <div>
            <span class="score-badge">relation: ${e.relation}</span>
            <span class="score-badge">w_int: ${e.mdqw_components.w_int}</span>
            <span class="score-badge">w_quant: ${e.mdqw_components.w_quant}</span>
            <span class="score-badge">w_sem: ${e.mdqw_components.w_sem}</span>
            <span class="score-badge">w_conf: ${e.mdqw_components.w_conf}</span>
          </div>`
          )
          .join("")}
      </div>`
      )
      .join("");
  } else {
    pathsCard.classList.add("hidden");
    pathsEl.innerHTML = "";
  }
}

const getAnswerBtn = document.getElementById("get-answer");
const answerStatusEl = document.getElementById("answer-status");
const answerTextEl = document.getElementById("answer-text");

async function getFinalAnswer() {
  const question = qEl.value.trim();
  if (!question) return;

  getAnswerBtn.disabled = true;
  answerStatusEl.textContent = "Calling Gemini API...";
  answerTextEl.textContent = "";

  try {
    const res = await fetch("/api/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) {
      answerStatusEl.textContent = "Error: " + (data.error || res.status);
      return;
    }
    answerStatusEl.textContent = "";
    answerTextEl.textContent = data.answer;
  } catch (err) {
    answerStatusEl.textContent = "Error: " + err;
  } finally {
    getAnswerBtn.disabled = false;
  }
}

runBtn.addEventListener("click", runQuery);
qEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) runQuery();
});
getAnswerBtn.addEventListener("click", getFinalAnswer);
