import { api, session, ApiError } from "../api.js";
import { busy, icon, LOGO, GOOGLE_G } from "../ui.js";
import { esc } from "../helpers.js";

function loadGoogleScript() {
  return new Promise((resolve, reject) => {
    if (window.google && window.google.accounts && window.google.accounts.id) return resolve();
    const s = Object.assign(document.createElement("script"), { src: "https://accounts.google.com/gsi/client", async: true });
    s.onload = resolve; s.onerror = () => reject(new Error("Could not load Google sign-in"));
    document.head.appendChild(s);
  });
}

export function renderLogin(root, { config, onLogin }) {
  root.innerHTML = `
  <div class="login-wrap">
    <section class="login-hero" aria-hidden="false">
      <div style="display:flex;align-items:center;gap:.65rem;font-weight:800;font-size:1.25rem">${LOGO}ChurnScope</div>
      <div>
        <h2>Keep the customers you can't afford to lose.</h2>
        <p class="lead">Know who is likely to leave, understand why, and decide who is worth a retention offer.</p>
        <ul class="benefits">
          <li><span class="ico">${icon("predict")}</span><div><strong>Score a customer in seconds</strong><span class="t">Fill in a few details and get a clear risk level.</span></div></li>
          <li><span class="ico">${icon("batch")}</span><div><strong>Check a whole list at once</strong><span class="t">Upload a spreadsheet, download the ranked results.</span></div></li>
          <li><span class="ico">${icon("model")}</span><div><strong>See how much to trust it</strong><span class="t">Honest accuracy numbers and the money it could save.</span></div></li>
        </ul>
      </div>
      <p class="muted small" style="margin:0">Your session ends when you close this tab.</p>
    </section>
    <section class="login-panel"><div class="login-card">
      <div class="mobile-only" style="display:none"></div>
      <h1>Sign in</h1>
      <p class="muted">Welcome back. Choose how you'd like to sign in.</p>
      <div id="err" aria-live="polite"></div>
      <div class="google-slot" id="google-slot"></div>
      <div class="divider">or sign in with your admin account</div>
      <form id="login-form" novalidate>
        <div class="field" style="margin-bottom:.9rem"><label for="email">Email</label>
          <input id="email" type="email" autocomplete="username" inputmode="email" required placeholder="you@example.com"></div>
        <div class="field" style="margin-bottom:1.1rem"><label for="password">Password</label>
          <div class="pw-wrap"><input id="password" type="password" autocomplete="current-password" required placeholder="Enter your password">
            <button type="button" id="toggle-pw" aria-label="Show password">Show</button></div></div>
        <button class="primary block" type="submit" style="min-height:52px;font-size:1.02rem">Sign in</button>
      </form>
    </div></section>
  </div>`;
  const $ = (s) => root.querySelector(s);
  const showError = (m) => { $("#err").innerHTML = m ? `<div class="alert error" role="alert">${esc(m)}</div>` : ""; };

  $("#toggle-pw").addEventListener("click", () => {
    const pw = $("#password"); const show = pw.type === "password";
    pw.type = show ? "text" : "password"; $("#toggle-pw").textContent = show ? "Hide" : "Show";
  });

  async function finish(promise) {
    try { const data = await promise; session.token = data.token; onLogin(data.user); }
    catch (e) {
      showError(e instanceof ApiError && e.status === 429
        ? `${e.message} Try again in about ${Math.ceil((e.retryAfter || 60) / 60)} minute(s).` : e.message);
    }
  }

  $("#login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault(); showError("");
    const email = $("#email").value.trim(), password = $("#password").value;
    if (!email || !password) return showError("Please enter your email and password.");
    const btn = $("#login-form button[type=submit]");
    busy(btn, true, "Signing in…");
    await finish(api("/api/auth/login", { method: "POST", json: { email, password }, auth: false }));
    busy(btn, false);
  });

  const slot = $("#google-slot");
  if (!config.google_client_id) {
    slot.innerHTML = `<button type="button" class="google-btn" disabled title="Google sign-in has not been set up on this server yet">${GOOGLE_G} Continue with Google</button>`;
    slot.insertAdjacentHTML("afterend", `<p class="hint center">Google sign-in is switched off until the server is configured.</p>`);
    return;
  }
  slot.innerHTML = `<span class="spinner"></span>`;
  loadGoogleScript().then(() => {
    window.google.accounts.id.initialize({
      client_id: config.google_client_id,
      callback: (resp) => { showError(""); finish(api("/api/auth/google", { method: "POST", json: { credential: resp.credential }, auth: false })); },
    });
    slot.innerHTML = "";
    window.google.accounts.id.renderButton(slot, { theme: "outline", size: "large", text: "continue_with", width: 380, logo_alignment: "left", shape: "rectangular" });
  }).catch(() => { slot.innerHTML = `<p class="hint">Google sign-in could not load. Check your internet connection.</p>`; });
}
