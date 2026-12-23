// Fold every code block into a bar that opens on click.
// The bar shows a cell label and the first line of the code; outputs stay visible.
(function () {
  "use strict";

  function firstLine(block) {
    var pre = block.querySelector("pre");
    if (!pre) return "";
    var lines = pre.textContent.split("\n");
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i].replace(/^(>>>|\.\.\.|\$)\s?/, "").trim();
      if (line && line.charAt(0) !== "#" && line.charAt(0) !== "%") return line;
    }
    return lines[0] ? lines[0].trim() : "";
  }

  function lineCount(block) {
    var pre = block.querySelector("pre");
    if (!pre) return 0;
    return pre.textContent.replace(/\n+$/, "").split("\n").length;
  }

  function fold(block) {
    if (block.closest("details")) return;
    var details = document.createElement("details");
    details.className = "bege-code";
    var summary = document.createElement("summary");

    var label = document.createElement("span");
    label.className = "bege-code-label";
    var prompt = block.previousElementSibling;
    if (prompt && prompt.classList.contains("bege-nb-prompt") && !prompt.classList.contains("bege-nb-out")) {
      label.textContent = prompt.textContent.replace(/:\s*$/, "");
      prompt.classList.add("bege-nb-prompt-folded");
    } else {
      label.textContent = "Code";
    }

    var preview = document.createElement("code");
    preview.className = "bege-code-preview";
    preview.textContent = firstLine(block);

    var meta = document.createElement("span");
    meta.className = "bege-code-meta";
    var n = lineCount(block);
    meta.textContent = n === 1 ? "1 line" : n + " lines";

    var action = document.createElement("span");
    action.className = "bege-code-action";

    summary.appendChild(label);
    summary.appendChild(preview);
    summary.appendChild(meta);
    summary.appendChild(action);
    details.appendChild(summary);
    block.parentNode.insertBefore(details, block);
    details.appendChild(block);
    return details;
  }

  function addPageToggle(article, folded) {
    if (folded.length < 3) return;
    var title = article.querySelector("h1");
    if (!title) return;
    var button = document.createElement("button");
    button.type = "button";
    button.className = "bege-code-toggle";
    button.textContent = "Show all code";
    button.addEventListener("click", function () {
      var open = button.getAttribute("aria-pressed") !== "true";
      folded.forEach(function (d) { d.open = open; });
      button.setAttribute("aria-pressed", open ? "true" : "false");
      button.textContent = open ? "Hide all code" : "Show all code";
    });
    title.insertAdjacentElement("afterend", button);
  }

  function run() {
    var article = document.querySelector(".md-content article") || document.body;
    var blocks = article.querySelectorAll('div[class*="highlight-"]');
    var folded = [];
    blocks.forEach(function (block) {
      var d = fold(block);
      if (d) folded.push(d);
    });
    // Open a folded block when a link points inside it.
    if (location.hash) {
      var target = document.getElementById(location.hash.slice(1));
      var holder = target && target.closest("details.bege-code");
      if (holder) holder.open = true;
    }
    addPageToggle(article, folded);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
  } else {
    run();
  }
})();
