(function () {
  "use strict";
  const form = () => document.getElementById("intake");

  function filled(name) {
    const input = form().elements[name];
    if (!input || input.value.trim() === "") return false;
    const zeroMissing = form().dataset.zeroMissing.split(",");
    return !(zeroMissing.includes(name) && Number(input.value) === 0);
  }

  const list = (text) => (text ? text.split(",") : []);
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  function update() {
    if (!form()) return;
    form().querySelectorAll("[data-service]").forEach((box) => {
      const data = box.dataset;
      const badge = box.querySelector("[data-badge]");
      const hint = box.querySelector("[data-hint]");
      const enabled = box.querySelector('input[name="services"]').checked;
      box.classList.toggle("off", !enabled);
      if (data.pending === "true") return;

      const count = list(data.fields).filter(filled).length;
      const core = list(data.core).filter(filled).length;
      const sex = form().elements.sex.value;
      let text = "Ready";
      let ready = false;
      if (data.binarySex === "true" && sex === "other") {
        text = "Sex ‘other’ not supported";
      } else {
        const missing = Math.max(
          list(data.required).filter((n) => !filled(n)).length,
          Number(data.minFields) - count,
          Number(data.minCore) - core,
        );
        if (missing > 0) text = plural(missing, "required field") + " missing";
        else ready = true;
      }
      badge.textContent = text;
      badge.className = "badge " + (ready ? "badge-ready" : "badge-missing");
      if (hint) hint.hidden = !(enabled && count > 0 && count < 10);
    });
  }

  function markInvalid() {
    if (!form()) return;
    form().querySelectorAll(".invalid").forEach((el) => el.classList.remove("invalid"));
    const banner = document.querySelector("[data-invalid]");
    if (!banner) return;
    list(banner.dataset.invalid).forEach((name) => {
      const input = form().elements[name];
      if (!input) return;
      input.closest(".field").classList.add("invalid");
      for (let node = input.closest("details"); node; node = node.parentElement.closest("details")) {
        node.open = true;
      }
    });
  }

  // Side by side, the results column ends at the bottom of the window, wherever the page is scrolled.
  function fit() {
    const pane = document.getElementById("results-pane");
    const wide = window.matchMedia("(min-width: 1100px)").matches;
    const top = Math.max(pane.getBoundingClientRect().top, 44);
    pane.style.maxHeight = wide ? `${window.innerHeight - top - 12}px` : "";
  }

  function refresh() { update(); markInvalid(); fit(); }

  window.addEventListener("scroll", fit, { passive: true });
  window.addEventListener("resize", fit);

  document.addEventListener("input", update);
  document.addEventListener("change", update);
  document.addEventListener("htmx:afterSettle", refresh);
  document.addEventListener("htmx:afterSwap", (event) => {
    if (event.detail.target.id !== "results") return;
    const pane = document.getElementById("results-pane");
    pane.scrollTop = 0;
    if (window.matchMedia("(max-width: 1099px)").matches) pane.scrollIntoView({ behavior: "smooth" });
  });
  document.addEventListener("htmx:sendError", () => {
    document.getElementById("results").innerHTML =
      '<div class="alert" role="alert"><strong>The server is not responding.</strong> ' +
      "Check that uvicorn is still running.</div>";
  });
  refresh();
})();
