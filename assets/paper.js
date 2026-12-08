(function () {
  var cb = document.getElementById("citebtn"), box = document.getElementById("citebox");
  if (cb) cb.addEventListener("click", function () { box.hidden = !box.hidden; });
  var cp = document.getElementById("copybib");
  if (cp) cp.addEventListener("click", function () {
    navigator.clipboard.writeText(document.getElementById("bib").textContent).then(function () { cp.textContent = "Copied"; setTimeout(function () { cp.textContent = "Copy BibTeX"; }, 1500); });
  });
  var dlg = document.getElementById("zoom");
  document.querySelectorAll("a.zoom").forEach(function (a) {
    a.addEventListener("click", function (e) { e.preventDefault(); dlg.querySelector("img").src = a.getAttribute("href"); dlg.showModal(); });
  });
  if (dlg) { dlg.addEventListener("click", function () { dlg.close(); }); }
  var prog = document.getElementById("prog");
  var links = Array.prototype.slice.call(document.querySelectorAll(".toc a"));
  var heads = links.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); }).filter(Boolean);
  function onScroll() {
    var h = document.documentElement, max = h.scrollHeight - h.clientHeight;
    if (prog) prog.style.width = (max > 0 ? 100 * h.scrollTop / max : 0) + "%";
    var cur = null;
    heads.forEach(function (el) { if (el.getBoundingClientRect().top < 120) cur = el.id; });
    links.forEach(function (a) {
      var on = a.getAttribute("href") === "#" + cur; a.classList.toggle("active", on);
    });
    document.querySelectorAll(".toc > ol > li").forEach(function (li) {
      li.classList.toggle("open", !!li.querySelector("a.active"));
    });
  }
  addEventListener("scroll", onScroll, { passive: true }); onScroll();
})();
