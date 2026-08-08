/* NestedLearnLab app shell: tab routing + control-widget toolkit. */
(function (NL) {
  "use strict";

  // ---------- UI widget toolkit ----------
  function el(tag, cls, txt) { const e = document.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; }

  const ui = {
    ctrl: function (parent, labelText) {
      const c = el("div", "ctrl");
      const l = el("label", null, labelText);
      c.appendChild(l); parent.appendChild(c); return c;
    },
    slider: function (parent, o) {
      const c = ui.ctrl(parent, o.label);
      const val = el("span", "val");
      const fmt = o.fmt || (v => v);
      const input = el("input"); input.type = "range";
      input.min = o.min; input.max = o.max; input.step = o.step != null ? o.step : 1; input.value = o.value;
      c.querySelector("label").appendChild(document.createTextNode(" "));
      c.querySelector("label").appendChild(val);
      c.appendChild(input);
      const api = { el: input, value: () => parseFloat(input.value) };
      function sync() { val.textContent = fmt(api.value()); }
      input.addEventListener("input", function () { sync(); if (o.oninput) o.oninput(api.value()); });
      sync();
      return api;
    },
    select: function (parent, o) {
      const c = ui.ctrl(parent, o.label);
      const s = el("select");
      o.options.forEach(function (op) { const opt = el("option", null, op[1]); opt.value = op[0]; s.appendChild(opt); });
      if (o.value != null) s.value = o.value;
      c.appendChild(s);
      const api = { el: s, value: () => s.value };
      s.addEventListener("change", function () { if (o.onchange) o.onchange(s.value); });
      return api;
    },
    seg: function (parent, o) {
      const c = ui.ctrl(parent, o.label);
      const wrap = el("div", "seg");
      let cur = o.value != null ? o.value : o.options[0][0];
      o.options.forEach(function (op) {
        const b = el("button", op[0] === cur ? "on" : null, op[1]); b.dataset.v = op[0];
        b.addEventListener("click", function () {
          cur = op[0];
          Array.prototype.forEach.call(wrap.children, function (ch) { ch.classList.toggle("on", ch.dataset.v === cur); });
          if (o.onchange) o.onchange(cur);
        });
        wrap.appendChild(b);
      });
      c.appendChild(wrap);
      return { value: () => cur };
    },
    button: function (parent, o) {
      const b = el("button", "act" + (o.primary ? " primary" : ""), o.text);
      if (o.id) b.id = o.id;
      b.addEventListener("click", o.onclick);
      // buttons live in a shared row
      let row = parent._btnrow;
      if (!row) { row = el("div", "ctrl"); const l = el("label", null, o.rowLabel || "Run"); row.appendChild(l); const rr = el("div", "btnrow"); row.appendChild(rr); parent.appendChild(row); parent._btnrow = row; row._rr = rr; }
      row._rr.appendChild(b);
      return b;
    },
    score: function (container, items) {
      container.innerHTML = "";
      items.forEach(function (it) {
        const s = el("div", "score");
        s.appendChild(el("div", "k", it.k));
        const v = el("div", "v" + (it.cls ? " " + it.cls : ""), it.v); s.appendChild(v);
        if (it.s) s.appendChild(el("div", "s", it.s));
        container.appendChild(s);
      });
    }
  };
  NL.ui = ui;
  NL.el = el;

  // yield helper so heavy loops don't freeze the tab
  NL.raf = function () { return new Promise(function (r) { requestAnimationFrame(function () { r(); }); }); };

  // ---------- tab routing ----------
  const inited = {};
  const initFns = { m1: "initM1", m2: "initM2", m3: "initM3", m4: "initM4", m5: "initM5", m6: "initM6" };

  function show(id) {
    document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.tab === id));
    document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === id));
    if (!inited[id] && window[initFns[id]]) { try { window[initFns[id]](); } catch (e) { console.error("init " + id, e); } inited[id] = true; }
  }

  document.querySelectorAll(".tab").forEach(function (t) {
    t.addEventListener("click", function () { show(t.dataset.tab); });
  });

  window.addEventListener("DOMContentLoaded", function () { show("m1"); });
  // in case DOMContentLoaded already fired
  if (document.readyState !== "loading") show("m1");
})(window.NL);
