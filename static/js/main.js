/* ── Estado global ─────────────────────────────────────────── */
let allArticles = [];

/* ── Elementos ─────────────────────────────────────────────── */
const btnFetch  = document.getElementById("btn-fetch");
const newsGrid  = document.getElementById("news-grid");
const loading   = document.getElementById("loading");
const statsBar  = document.getElementById("stats-bar");
const filtersEl = document.getElementById("filters");

/* ── Buscar notícias ────────────────────────────────────────── */
btnFetch.addEventListener("click", async () => {
  btnFetch.disabled = true;
  btnFetch.innerHTML = '<span class="btn-icon">⟳</span> Buscando...';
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
    btnFetch.innerHTML = '<span class="btn-icon">⟳</span> Atualizar Notícias';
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

  const verdictClass = noModel ? "verdict-null"
    : verdict === "REAL"    ? "verdict-real"
    : verdict === "INCERTO" ? "verdict-incerto"
    : "verdict-fake";
  const verdictText  = noModel ? "—" : verdict;
  const barClass     = verdict === "REAL" ? "real" : verdict === "INCERTO" ? "incerto" : "fake";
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
  const total   = articles.length;
  const real    = articles.filter(a => a.verdict === "REAL").length;
  const fake    = articles.filter(a => a.verdict === "FAKE").length;
  const incerto = articles.filter(a => a.verdict === "INCERTO").length;
  const confs   = articles.filter(a => a.confidence).map(a => a.confidence);
  const avg     = confs.length ? (confs.reduce((s, c) => s + c, 0) / confs.length).toFixed(1) : 0;

  document.getElementById("stat-total").textContent   = total;
  document.getElementById("stat-real").textContent    = real;
  document.getElementById("stat-fake").textContent    = fake;
  document.getElementById("stat-incerto").textContent = incerto;
  document.getElementById("stat-conf").textContent    = avg + "%";

  statsBar.classList.remove("hidden");
}

/* ── Util ───────────────────────────────────────────────────── */
function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
