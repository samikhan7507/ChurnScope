import { api, session } from "./api.js";
import { esc, initials } from "./helpers.js";
import { icon, LOGO, skeleton } from "./ui.js";
import { renderLogin } from "./pages/login.js";

const root = document.getElementById("app");
const state = { config: null, user: null, configAt: 0, navId: 0, shell: false, installPrompt: null };

// Pages are loaded on demand, so the first screen only downloads what it needs.
const ROUTES = {
  predict: { title: "Predict", icon: "predict", group: "Workspace", load: () => import("./pages/predict.js"), fn: "renderPredict" },
  batch: { title: "Batch upload", icon: "batch", group: "Workspace", load: () => import("./pages/batch.js"), fn: "renderBatch" },
  model: { title: "Model performance", icon: "model", group: "Insights", load: () => import("./pages/model.js"), fn: "renderModel" },
  history: { title: "History", icon: "history", group: "Insights", load: () => import("./pages/history.js"), fn: "renderHistory" },
  admin: { title: "Admin", icon: "admin", group: "Admin", load: () => import("./pages/admin.js"), fn: "renderAdmin", adminOnly: true },
};
const visibleRoutes = () => Object.entries(ROUTES).filter(([, r]) => !r.adminOnly || state.user?.role === "admin");
const currentRoute = () => {
  const name = (location.hash.replace(/^#\/?/, "") || "predict").split("?")[0];
  return ROUTES[name] && visibleRoutes().some(([k]) => k === name) ? name : "predict";
};

async function refreshConfig(force = false) {
  if (!force && state.config && Date.now() - state.configAt < 45000) return;
  state.config = await api("/api/config", { auth: false });
  state.configAt = Date.now();
}

function showLogin() {
  state.user = null; state.shell = false;
  document.title = "Sign in · ChurnScope";
  renderLogin(root, { config: state.config, onLogin: (user) => { state.user = user; location.hash = "#/predict"; start(); } });
}

function logout() {
  session.token = null;
  if (window.google?.accounts?.id) window.google.accounts.id.disableAutoSelect();
  history.replaceState(null, "", location.pathname);
  showLogin();
}

// ---- shell (built once, never re-rendered on navigation) ---------------------------------
function mountShell() {
  const u = state.user;
  const groups = {};
  for (const [k, r] of visibleRoutes()) (groups[r.group] ||= []).push([k, r]);
  const nav = Object.entries(groups).map(([g, items]) => `<div class="nav-group">${esc(g)}</div>` + items.map(([k, r]) =>
    `<a class="nav-item" data-route="${k}" href="#/${k}">${icon(r.icon)}<span>${esc(r.title)}</span></a>`).join("")).join("");
  const avatar = u.picture
    ? `<img class="avatar" src="${esc(u.picture)}" alt="" referrerpolicy="no-referrer">`
    : `<span class="avatar">${esc(initials(u.name || u.email))}</span>`;
  root.innerHTML = `
  <div class="app">
    <div class="scrim" id="scrim"></div>
    <aside class="sidebar" id="sidebar" aria-label="Sidebar">
      <a class="brand" href="#/predict">${LOGO}<span>ChurnScope</span></a>
      <nav aria-label="Main">${nav}</nav>
      <div class="side-foot">
        <div class="install-card hidden" id="install-card"><strong>Install ChurnScope</strong>Open it like a normal app from your desktop or phone.
          <div class="row"><button class="primary small" id="install-btn">${icon("install")} Install</button></div></div>
        <button class="link small" id="how-install" style="justify-content:flex-start">${icon("install")} How to install</button>
        <div class="usercard">${avatar}<div class="who"><strong>${esc(u.name || u.email)}</strong><span>${u.role === "admin" ? "Administrator" : "Analyst"}</span></div>
          <button class="icon-btn" id="logout" title="Sign out" aria-label="Sign out">${icon("logout")}</button></div>
      </div>
    </aside>
    <div class="content">
      <header class="mobile-bar"><button class="icon-btn" id="menu" aria-label="Open menu">${icon("menu")}</button>
        <a class="brand" href="#/predict">${LOGO}<span>ChurnScope</span></a></header>
      <main id="view" tabindex="-1"><div id="banner"></div><div id="page"></div></main>
    </div>
  </div>
  <dialog id="install-help"><h2>Install ChurnScope</h2>
    <ol><li><b>Chrome or Edge on a computer:</b> click the install icon at the right end of the address bar, or open the browser menu and choose <em>Install ChurnScope</em>.</li>
    <li><b>Android (Chrome):</b> menu (⋮) → <em>Install app</em> or <em>Add to Home screen</em>.</li>
    <li><b>iPhone / iPad (Safari):</b> Share button → <em>Add to Home Screen</em>.</li></ol>
    <p class="muted small">Installing needs a secure address: <code>localhost</code> or an <code>https://</code> site.</p>
    <form method="dialog"><button class="primary">Got it</button></form></dialog>`;
  const sidebar = document.getElementById("sidebar"), scrim = document.getElementById("scrim");
  const setOpen = (open) => { sidebar.classList.toggle("open", open); scrim.classList.toggle("show", open); };
  document.getElementById("menu").addEventListener("click", () => setOpen(true));
  scrim.addEventListener("click", () => setOpen(false));
  sidebar.addEventListener("click", (e) => { if (e.target.closest("a.nav-item")) setOpen(false); });
  document.getElementById("logout").addEventListener("click", logout);
  document.getElementById("how-install").addEventListener("click", () => document.getElementById("install-help").showModal());
  document.getElementById("install-btn").addEventListener("click", async () => {
    if (!state.installPrompt) return;
    state.installPrompt.prompt(); await state.installPrompt.userChoice; state.installPrompt = null;
    document.getElementById("install-card").classList.add("hidden");
  });
  syncInstallCard();
  state.shell = true;
}

function syncInstallCard() {
  document.getElementById("install-card")?.classList.toggle("hidden", !state.installPrompt);
}

function renderBanner() {
  const m = state.config?.model, el = document.getElementById("banner");
  if (!el) return;
  el.innerHTML = !m ? "" : !m.ready
    ? `<div class="banner" role="alert"><strong>No model is loaded.</strong> ${esc(m.error || "")}</div>`
    : m.data_source !== "real"
      ? `<div class="banner" role="note"><strong>Demo model.</strong> It was trained on synthetic data, so scores are for illustration only.</div>` : "";
}

async function navigate() {
  const name = currentRoute(), route = ROUTES[name], id = ++state.navId;
  document.querySelectorAll(".nav-item").forEach((a) => {
    const on = a.dataset.route === name; a.classList.toggle("active", on);
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  document.title = `${route.title} · ChurnScope`;
  const page = document.getElementById("page");
  page.innerHTML = skeleton();
  try {
    const [mod] = await Promise.all([route.load(), refreshConfig().catch(() => {})]);
    if (id !== state.navId) return;            // user already clicked somewhere else
    renderBanner();
    page.innerHTML = "";
    await mod[route.fn](page, { user: state.user, config: state.config, refreshConfig: () => refreshConfig(true).then(renderBanner) });
  } catch (e) {
    if (id === state.navId) page.innerHTML = `<div class="alert error" role="alert">${esc(e.message)}</div>`;
  }
  if (id === state.navId) window.scrollTo({ top: 0 });
}

function start() {
  if (!state.shell) mountShell();
  navigate();
}

// ---- boot: ask for config and the session at the same time -------------------------------
window.addEventListener("hashchange", () => { if (state.user && state.shell) navigate(); });
window.addEventListener("cs:logout", () => showLogin());
window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); state.installPrompt = e; syncInstallCard(); });
window.addEventListener("appinstalled", () => { state.installPrompt = null; syncInstallCard(); });

(async function boot() {
  try {
    const [config, me] = await Promise.all([
      api("/api/config", { auth: false }),
      session.token ? api("/api/auth/me").catch(() => null) : Promise.resolve(null),
    ]);
    state.config = config; state.configAt = Date.now();
    if (me?.user) { state.user = me.user; start(); } else { session.token = null; showLogin(); }
  } catch (e) {
    root.innerHTML = `<div class="splash"><div class="card center" style="max-width:420px"><h2>Can't reach the server</h2>
      <p class="muted">${esc(e.message)}</p><button class="primary" id="retry">Try again</button></div></div>`;
    document.getElementById("retry").addEventListener("click", () => location.reload());
  }
  if ("serviceWorker" in navigator) {
    const register = () => navigator.serviceWorker.register("sw.js").catch(() => {});
    if (document.readyState === "complete") register(); else window.addEventListener("load", register);
  }
})();
