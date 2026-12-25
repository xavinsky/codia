/* Zoom, thème et menu latéral. */
/* ---------- Zoom (partagé) ---------- */
const ZOOM_KEY = "memo-zoom", ZOOM_MIN = 0.8, ZOOM_MAX = 1.6, ZOOM_STEP = 0.1, ZOOM_BASE = 1.2;
let currentZoom = parseFloat(stockage.get(ZOOM_KEY)) || 1;
function applyZoom(z){
  currentZoom = Math.round(Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, z)) * 100) / 100;
  document.documentElement.style.zoom = currentZoom * ZOOM_BASE;
  stockage.set(ZOOM_KEY, currentZoom);
  document.getElementById("zoom-level").textContent = Math.round(currentZoom * 100) + "%";
}
document.getElementById("zoom-out").addEventListener("click", () => {
  applyZoom(currentZoom - ZOOM_STEP);
});
document.getElementById("zoom-in").addEventListener("click", () => {
  applyZoom(currentZoom + ZOOM_STEP);
});
applyZoom(currentZoom);

/* ---------- Thème clair/sombre ---------- */
const THEME_KEY = "memo-theme";
const themeToggleBtn = document.getElementById("theme-toggle");
function currentIsDark(){
  const explicit = document.documentElement.getAttribute("data-theme");
  if (explicit === "dark") return true;
  if (explicit === "light") return false;
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
}
function syncThemeToggle(){
  themeToggleBtn.setAttribute("aria-pressed", String(currentIsDark()));
  themeToggleBtn.setAttribute("aria-label", currentIsDark() ? "Passer en mode clair" : "Passer en mode sombre");
}
themeToggleBtn.addEventListener("click", () => {
  const next = currentIsDark() ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  stockage.set(THEME_KEY, next);
  syncThemeToggle();
});
syncThemeToggle();

/* ---------- Barre de défilement du menu latéral (indépendante du zoom) ---------- */
/* Icônes calquées sur show_hide_bar.png (Xavier) : un document à lignes avec une barre de
   défilement sur le bord droit (visible seulement à l'état ON) + une pastille œil/œil barré en
   bas à gauche — pas un simple œil générique, pour que l'icône dise clairement "barre de
   défilement", pas juste "visible/masqué". */
const ICON_SCROLLBAR_ON = '<svg viewBox="0 0 24 24">'
  + '<rect x="7" y="2" width="12" height="15" rx="2" fill="none" stroke="#7C88A6" stroke-width="1.4"/>'
  + '<line x1="9.5" y1="6" x2="15" y2="6" stroke="#B7C0D6" stroke-width="1.3" stroke-linecap="round"/>'
  + '<line x1="9.5" y1="9" x2="15" y2="9" stroke="#B7C0D6" stroke-width="1.3" stroke-linecap="round"/>'
  + '<line x1="9.5" y1="12" x2="13" y2="12" stroke="#B7C0D6" stroke-width="1.3" stroke-linecap="round"/>'
  + '<rect x="16.2" y="4" width="1.8" height="7" rx="0.9" fill="var(--accent)"/>'
  + '<g transform="translate(-0.5,12) scale(0.55)" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
  + '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>'
  + '<circle cx="12" cy="12" r="3" fill="var(--accent)" stroke="none"/>'
  + '</g></svg>';
const ICON_SCROLLBAR_OFF = '<svg viewBox="0 0 24 24">'
  + '<rect x="7" y="2" width="12" height="15" rx="2" fill="none" stroke="#7C88A6" stroke-width="1.4"/>'
  + '<line x1="9.5" y1="6" x2="15" y2="6" stroke="#B7C0D6" stroke-width="1.3" stroke-linecap="round"/>'
  + '<line x1="9.5" y1="9" x2="15" y2="9" stroke="#B7C0D6" stroke-width="1.3" stroke-linecap="round"/>'
  + '<line x1="9.5" y1="12" x2="13" y2="12" stroke="#B7C0D6" stroke-width="1.3" stroke-linecap="round"/>'
  + '<g transform="translate(-0.5,12) scale(0.55)" fill="none" stroke="#3F4756" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
  + '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>'
  + '<circle cx="12" cy="12" r="3" fill="#3F4756" stroke="none"/>'
  + '<line x1="1" y1="4" x2="23" y2="20"/>'
  + '</g></svg>';
const SCROLLBAR_KEY = "memo-sidebar-scrollbar";
const scrollbarToggleBtn = document.getElementById("scrollbar-toggle");
const sidebarScrollEl = document.getElementById("sidebar-scroll");
function applyScrollbarPref(visible){
  sidebarScrollEl.classList.toggle("scrollbar-visible", visible);
  scrollbarToggleBtn.classList.toggle("active", visible);
  scrollbarToggleBtn.innerHTML = visible ? ICON_SCROLLBAR_ON : ICON_SCROLLBAR_OFF;
  scrollbarToggleBtn.setAttribute("aria-pressed", visible ? "true" : "false");
  stockage.set(SCROLLBAR_KEY, visible ? "1" : "0");
}
scrollbarToggleBtn.addEventListener("click", () => {
  applyScrollbarPref(!sidebarScrollEl.classList.contains("scrollbar-visible"));
});
applyScrollbarPref(stockage.get(SCROLLBAR_KEY) === "1");

/* ---------- Menu latéral masquable ---------- */
const SIDEBAR_KEY = "memo-sidebar-cachee";
function applySidebarPref(cachee){
  document.documentElement.classList.toggle("sidebar-cachee", cachee);
  stockage.set(SIDEBAR_KEY, cachee ? "1" : "0");
}
// Petit écran : le menu est fermé par défaut, sans toucher à la préférence enregistrée
const petitEcran = window.matchMedia("(max-width:820px)");
const menuOuvert = () => document.documentElement.classList.contains("menu-ouvert");
document.getElementById("sidebar-toggle").addEventListener("click", () => {
  if (petitEcran.matches) document.documentElement.classList.remove("menu-ouvert");
  else applySidebarPref(true);
});
document.getElementById("sidebar-show").addEventListener("click", () => {
  if (petitEcran.matches) document.documentElement.classList.toggle("menu-ouvert");
  else applySidebarPref(false);
});
document.getElementById("sidebar").addEventListener("click", e => {
  if (!menuOuvert() || !e.target.closest("a, .nav-letter")) return;
  document.documentElement.classList.remove("menu-ouvert");
  window.scrollTo(0, 0);
});
document.addEventListener("keydown", e => {
  const cible = e.target;
  if (e.key.toLowerCase() !== "m" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (cible.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(cible.tagName)) return;
  e.preventDefault();
  applySidebarPref(!document.documentElement.classList.contains("sidebar-cachee"));
});
applySidebarPref(stockage.get(SIDEBAR_KEY) === "1");
