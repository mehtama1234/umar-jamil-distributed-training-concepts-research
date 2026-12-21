/* Sense-to-Silicon Platform Drawing Set — interactive controls */
(function(){
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("s2s_platform_theme");
  if (savedTheme === "dark" || savedTheme === "light") {
    root.setAttribute("data-theme", savedTheme);
  } else {
    root.setAttribute("data-theme", "light");
  }
  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    const syncLabel = () => {
      const cur = root.getAttribute("data-theme") || "light";
      themeBtn.textContent = cur === "dark" ? "Paper" : "Dark";
    };
    syncLabel();
    themeBtn.addEventListener("click", () => {
      const next = (root.getAttribute("data-theme") || "light") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("s2s_platform_theme", next);
      syncLabel();
    });
  }
  const menuBtn = document.getElementById("menu-btn");
  const nav = document.getElementById("nav");
  if (menuBtn && nav) {
    menuBtn.addEventListener("click", () => {
      const open = nav.classList.toggle("open");
      menuBtn.setAttribute("aria-expanded", String(open));
    });
  }
})();
