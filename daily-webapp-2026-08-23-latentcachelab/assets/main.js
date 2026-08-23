/* =====================================================================
   LatentCacheLab — main.js  (tab navigation + boot)
   ===================================================================== */
(function () {
  "use strict";
  function showModule(id) {
    document.querySelectorAll(".module").forEach(m => m.classList.toggle("active", m.id === id));
    document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("active", b.dataset.m === id));
    // canvases sized while hidden read width 0; redraw now that this one is visible
    if (window.LCLModules) window.LCLModules.redrawActive();
    try { history.replaceState(null, "", "#" + id); } catch (e) {}
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("#tabs button").forEach(b => {
      b.addEventListener("click", () => showModule(b.dataset.m));
    });
    if (window.LCLModules) window.LCLModules.initModules();
    const hash = (location.hash || "").replace("#", "");
    if (hash && document.getElementById(hash)) showModule(hash);
    else if (window.LCLModules) window.LCLModules.redrawActive();
  });
})();
