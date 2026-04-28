/* ── Estado global ─────────────────────────────────────────── */
let allArticles = [];

/* ── Elementos ─────────────────────────────────────────────── */
const btnFetch    = document.getElementById("btn-fetch");
const btnVerify   = document.getElementById("btn-verify");
const newsGrid    = document.getElementById("news-grid");
const loading     = document.getElementById("loading");
const statsBar    = document.getElementById("stats-bar");
const filtersEl   = document.getElementById("filters");
const manualText  = document.getElementById("manual-text");
const verifyRes   = document.getElementById("verify-result");

/* ── Buscar notícias ────────────────────────────────────────── */
btnFetch.addEventListener("click", async () => {
  btnFetch.disabled = true;
  btnFetch.innerHTML = 'Buscando...';
  newsGrid.innerHTML = "";
  loading.classList.remove("hidden");
  statsBar.classList.add("hidden");
  filtersEl.classList.add("hidden");

  try {
    const res  = await fetch("/api/news");
    const data = await res.json();
    allArticles = data;
    renderArticles(allArticles);
    renderStats(allArticles);
    filtersEl.classList.remove("hidden");
  } catch (err) {
    newsGrid.innerHTML = `<p style="color:var(--red);grid-column:1/-1">
      Erro ao buscar notícias. Verifique sua conexão.</p>`;
  } finally {
    loading.classList.add("hidden");
    btnFetch.disabled = false;
    btnFetch.innerHTML = 'Atualizar Notícias';
  }
});

/* ── Filtros de categoria ────────────────────────────────────── */
filtersEl.addEventListener("click", (e) => {
  const btn = e.target.closest(".filter-btn");
  if (!btn) return;
  filtersEl.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  const cat = btn.dataset.cat;
  const filtered = cat === "Todos"
    ? allArticles
    : allArticles.filter(a => a.category?.name === cat);
  renderArticles(filtered);
});

/* ── Renderizar grade de notícias ───────────────────────────── */
function renderArticles(articles) {
  if (!articles.length) {
    newsGrid.innerHTML = `<p style="color:var(--sub);grid-column:1/-1;text-align:center;padding:2rem">
      Nenhuma notícia encontrada para esta categoria.</p>`;
    return;
  }
  newsGrid.innerHTML = articles.map(cardHTML).join("");
}

function cardHTML(a) {
  const cat     = a.category || { name: "Geral", color: "#6b7280" };
  const verdict = a.verdict;
  const conf    = a.confidence;
  const noModel = verdict === null;

  const verdictClass = noModel ? "verdict-null" : (verdict === "REAL" ? "verdict-real" : "verdict-fake");
  const verdictText  = noModel ? "—" : verdict;
  const barClass     = verdict === "REAL" ? "real" : "fake";
  const barWidth     = conf ? `${conf}%` : "0%";
  const confText     = conf ? `${conf}%` : "—";

  return `
  <div class="news-card" data-cat="${escHtml(cat.name)}">
    <div class="card-top">
      <span class="cat-badge" style="background:${cat.color}22;color:${cat.color};border:1px solid ${cat.color}44">
        ${escHtml(cat.name)}
      </span>
      <span class="source-tag">${escHtml(a.source)}</span>
    </div>

    <h3 class="card-title">
      <a href="${escHtml(a.link)}" target="_blank" rel="noopener">
        ${escHtml(a.title)}
      </a>
    </h3>

    <p class="card-summary">${escHtml(a.summary)}</p>

    <div class="card-footer">
      <div class="verdict-row">
        <span class="verdict-badge ${verdictClass}">${verdictText}</span>
        <span class="confidence-label">Confiança: <strong>${confText}</strong></span>
      </div>
      <div class="conf-bar-wrap">
        <div class="conf-bar ${barClass}" style="width:${barWidth}"></div>
      </div>
      <span class="card-date">${escHtml(a.published)}</span>
    </div>
  </div>`;
}

/* ── Stats ──────────────────────────────────────────────────── */
function renderStats(articles) {
  const total = articles.length;
  const real  = articles.filter(a => a.verdict === "REAL").length;
  const fake  = articles.filter(a => a.verdict === "FAKE").length;
  const confs = articles.filter(a => a.confidence).map(a => a.confidence);
  const avg   = confs.length ? (confs.reduce((s, c) => s + c, 0) / confs.length).toFixed(1) : 0;

  document.getElementById("stat-total").textContent = total;
  document.getElementById("stat-real").textContent  = real;
  document.getElementById("stat-fake").textContent  = fake;
  document.getElementById("stat-conf").textContent  = avg + "%";

  statsBar.classList.remove("hidden");
}

/* ── Verificação manual ─────────────────────────────────────── */
btnVerify.addEventListener("click", async () => {
  const text = manualText.value.trim();
  if (!text) {
    manualText.focus();
    return;
  }

  btnVerify.disabled = true;
  btnVerify.innerHTML = 'Analisando...';
  verifyRes.classList.add("hidden");

  try {
    const res  = await fetch("/api/verify", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ text }),
    });
    const data = await res.json();

    if (data.error) throw new Error(data.error);

    const isReal = data.verdict === "REAL";
    const cat    = data.category || { name: "Geral", color: "#6b7280" };

    verifyRes.className = `verify-result ${isReal ? "real" : "fake"}`;
    verifyRes.innerHTML = `
      <div class="result-top">
        <span class="result-verdict ${isReal ? "real" : "fake"}">
          ${isReal ? "REAL" : "FAKE"}
        </span>
        <div class="result-meta">
          <span class="result-conf">
            Confiança: <strong>${data.confidence}%</strong>
          </span>
          <div class="result-conf-bar-wrap">
            <div class="result-conf-bar ${isReal ? "real" : "fake"}"
                 style="width:${data.confidence}%"></div>
          </div>
        </div>
        <span class="cat-badge" style="background:${cat.color}22;color:${cat.color};border:1px solid ${cat.color}44">
          ${escHtml(cat.name)}
        </span>
      </div>
      <p style="color:var(--sub);font-size:.85rem">
        Com base nos padrões linguísticos detectados pelo modelo TF-IDF +
        PassiveAggressiveClassifier, esta notícia foi classificada como
        <strong style="color:${isReal ? "var(--green)" : "var(--red)"}">
          ${isReal ? "REAL" : "FALSA"}
        </strong>
        com <strong>${data.confidence}%</strong> de confiança.
      </p>`;

    verifyRes.classList.remove("hidden");
  } catch (err) {
    verifyRes.className = "verify-result fake";
    verifyRes.innerHTML = `<p style="color:var(--red)">Erro: ${escHtml(err.message)}</p>`;
    verifyRes.classList.remove("hidden");
  } finally {
    btnVerify.disabled = false;
    btnVerify.innerHTML = 'Analisar Notícia';
  }
});

/* ── Util ───────────────────────────────────────────────────── */
function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
