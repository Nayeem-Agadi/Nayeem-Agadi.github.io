(function () {
  var root = document.documentElement;
  function current() {
    return root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  function label() {
    var b = document.getElementById("themebtn");
    if (b) { var d = current() === "dark"; b.textContent = d ? "☀ light" : "☾ dark"; b.setAttribute("aria-label", d ? "Switch to light theme" : "Switch to dark theme"); }
  }
  window.toggleTheme = function () {
    var next = current() === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) {}
    label();
  };
  document.addEventListener("DOMContentLoaded", function () {
    var b = document.getElementById("themebtn");
    if (b) b.addEventListener("click", window.toggleTheme);
    label();
  });
  if (document.readyState !== "loading") label();
})();
