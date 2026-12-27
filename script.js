(() => {
  "use strict";

  // =========================================================================
  // 1. SELECTED PUBLICATIONS ON HOMEPAGE (sourced from publications-data.js)
  // =========================================================================
  const pubState = {
    expanded: new Set(),
    openBib: null,
    copiedBibIdx: null,
    stripAsterisk: true
  };

  function renderSelected() {
    const listEl = document.getElementById("pubList");
    if (!listEl || !window.PUBLICATIONS || !window.renderPublicationList) return;
    const selected = window.PUBLICATIONS.filter((p) => p.selected);
    const countEl = document.getElementById("pubCountLabel");
    if (countEl) {
      countEl.textContent = `Selected (${selected.length} of ${window.PUBLICATIONS.length})`;
    }
    window.renderPublicationList(listEl, selected, pubState, renderSelected);
  }

  // =========================================================================
  // 2. OBFUSCATED EMAIL CLICK-TO-COPY (No raw mailto: in static HTML)
  // =========================================================================
  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise((resolve) => {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
      } catch (err) {}
      document.body.removeChild(ta);
      resolve();
    });
  }

  const EMAIL_PARTS = ["dipkamal", "amazon", "com"];
  document.querySelectorAll("[data-copy-email]").forEach((btn) => {
    const defaultLabel = btn.textContent;
    btn.addEventListener("click", () => {
      const address = `${EMAIL_PARTS[0]}@${EMAIL_PARTS[1]}.${EMAIL_PARTS[2]}`;
      copyText(address).then(() => {
        btn.classList.add("is-copied");
        btn.textContent = "Copied ✓";
        window.setTimeout(() => {
          btn.classList.remove("is-copied");
          btn.textContent = defaultLabel;
        }, 2000);
      });
    });
  });

  // =========================================================================
  // 3. SCROLL REVEAL, ACTIVE NAV SPY & SEATTLE CLOCK
  // =========================================================================
  const reveals = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.06 }
    );
    reveals.forEach((el) => observer.observe(el));
  } else {
    reveals.forEach((el) => el.classList.add("visible"));
  }

  const navLinks = document.querySelectorAll("[data-nav]");
  const trackedSections = ["research", "trajectory", "mentorship", "outside"]
    .map((id) => document.getElementById(id))
    .filter(Boolean);

  window.addEventListener(
    "scroll",
    () => {
      const y = window.scrollY + 140;
      let current = "";
      trackedSections.forEach((section) => {
        if (section.offsetTop <= y) current = section.id;
      });
      navLinks.forEach((link) => {
        link.classList.toggle("active", link.dataset.nav === current);
      });
    },
    { passive: true }
  );

  function updateSeattleClock() {
    const el = document.getElementById("seattleTime");
    if (!el) return;
    try {
      const formatted = new Intl.DateTimeFormat("en-US", {
        timeZone: "America/Los_Angeles",
        hour: "numeric",
        minute: "2-digit"
      }).format(new Date());
      el.textContent = `Seattle, WA · ${formatted}`;
    } catch (err) {
      el.textContent = "Seattle, WA";
    }
  }

  updateSeattleClock();
  window.setInterval(updateSeattleClock, 30000);
  renderSelected();
})();
