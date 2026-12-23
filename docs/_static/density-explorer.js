/* All PDFs are evaluated by the Python package at the displayed settings. */
(() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const labels = {p: "p · good-environment shape", n: "n · bad-environment shape",
    sigma_p: "σp · good-environment scale", sigma_n: "σn · bad-environment scale"};
  const names = {p: "p", n: "n", sigma_p: "sigma_p", sigma_n: "sigma_n"};
  function svgNode(tag, attributes, text) {
    const node = document.createElementNS(NS, tag);
    Object.entries(attributes || {}).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  async function initialize(root) {
    if (root.dataset.ready) return;
    root.dataset.ready = "loading";
    try {
      const response = await fetch(root.dataset.source);
      if (!response.ok) throw new Error("PDF settings could not be loaded");
      const data = await response.json();
      const baseline = data.presets[0].values.slice();
      let values = baseline.slice();
      const key = a => a.join(":");
      const base = data.curves[key(baseline)];
      const svg = root.querySelector("svg");
      const compare = root.querySelector("[data-compare]");
      const wide = root.querySelector("[data-wide]");
      const status = root.querySelector(".bege-explorer-status");
      const presetButtons = [];
      const valueButtons = [];
      function draw() {
        const current = data.curves[key(values)];
        const preset = data.presets.find(p => key(p.values) === key(values));
        const description = preset ? preset.description : "Custom combination: each parameter has the value selected above. The mean remains zero.";
        root.querySelector(".bege-explorer-description").textContent = description;
        presetButtons.forEach(({button, preset: p}) => button.setAttribute("aria-pressed", String(key(p.values) === key(values))));
        valueButtons.forEach(({button, index, value}) => button.setAttribute("aria-pressed", String(values[index] === value)));
        root.querySelectorAll("[data-moment]").forEach(node => {
          const value = current.moments[node.dataset.moment];
          node.textContent = (Math.abs(value) < .00005 ? 0 : value).toFixed(4);
        });
        const limit = wide.checked ? 12 : 6;
        const positions = data.x.map((x, i) => ({x, i})).filter(p => Math.abs(p.x) <= limit);
        let maximum = 0;
        positions.forEach(p => { maximum = Math.max(maximum, current.pdf[p.i], compare.checked ? base.pdf[p.i] : 0); });
        const ymax = maximum * 1.12;
        const chartWidth = Math.max(300, Math.round(svg.getBoundingClientRect().width || 840));
        const chartHeight = chartWidth < 450 ? 350 : 400;
        svg.setAttribute("viewBox", `0 0 ${chartWidth} ${chartHeight}`);
        const margin = {left: 52, right: 16, top: 18, bottom: 54};
        const width = chartWidth - margin.left - margin.right;
        const height = chartHeight - margin.top - margin.bottom;
        const X = x => margin.left + (x + limit) / (2 * limit) * width;
        const Y = y => margin.top + height - y / ymax * height;
        const group = svgNode("g", {"data-plot": ""});
        // Round tick steps (1, 2 or 5 times a power of ten), about four per axis.
        const magnitude = 10 ** Math.floor(Math.log10(ymax / 4));
        const step = [1, 2, 5, 10].map(m => m * magnitude).find(s => s >= ymax / 4);
        const decimals = Math.max(0, Math.ceil(-Math.log10(step) - 1e-9));
        for (let value = 0; value <= ymax + 1e-12; value += step) {
          const y = Y(value);
          group.append(svgNode("line", {x1: margin.left, x2: chartWidth-margin.right, y1: y, y2: y, class: "bege-chart-grid"}));
          group.append(svgNode("text", {x: margin.left-10, y: y+4, "text-anchor": "end", class: "bege-chart-tick"}, value.toFixed(decimals)));
        }
        const tickCount = chartWidth < 450 ? 2 : 3;
        for (let tick = -tickCount; tick <= tickCount; tick++) {
          const value = tick * limit / tickCount;
          group.append(svgNode("text", {x: X(value), y: chartHeight-margin.bottom+24, "text-anchor": "middle", class: "bege-chart-tick"}, String(value)));
        }
        group.append(svgNode("line", {x1: X(0), x2: X(0), y1: margin.top, y2: chartHeight-margin.bottom, class: "bege-chart-zero"}));
        function curve(pdf, className) {
          const d = positions.map(({x, i}, j) => `${j ? "L" : "M"}${X(x).toFixed(2)},${Y(pdf[i]).toFixed(2)}`).join(" ");
          group.append(svgNode("path", {d, class: className, fill: "none", "vector-effect": "non-scaling-stroke"}));
        }
        if (compare.checked) curve(base.pdf, "bege-chart-baseline");
        curve(current.pdf, "bege-chart-selected");
        group.append(svgNode("text", {x: margin.left+width/2, y: chartHeight-7, "text-anchor": "middle", class: "bege-chart-label"}, "Shock u"));
        group.append(svgNode("text", {transform: `translate(15,${margin.top+height/2}) rotate(-90)`, "text-anchor": "middle", class: "bege-chart-label"}, "Density"));
        const previous = svg.querySelector("[data-plot]");
        if (previous) previous.remove();
        svg.append(group);
        root.querySelector(".bege-legend-baseline").hidden = !compare.checked;
        const setting = data.parameters.map((p, i) => `${names[p]}=${values[i]}`).join(", ");
        status.textContent = `${preset ? preset.label : "Custom setting"}: ${setting}.`;
        svg.querySelector("desc").textContent = `PDF for ${setting}. Variance ${current.moments.variance.toFixed(4)}, skewness ${current.moments.skewness.toFixed(4)}, kurtosis ${current.moments.kurtosis.toFixed(4)}.`;
        root.querySelector(".bege-explorer-code code").textContent =
          `import numpy as np\nimport bege_current.api as bg\n\nu = np.linspace(-${limit}, ${limit}, 1201)\npdf = bg.bege_pdf(\n    u, p=${values[0]}, n=${values[1]},\n    sigma_p=${values[2]}, sigma_n=${values[3]},\n)`;
        root.dataset.setting = key(values);
      }
      data.presets.forEach(preset => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = preset.label;
        button.addEventListener("click", () => { values = preset.values.slice(); draw(); });
        presetButtons.push({button, preset});
        root.querySelector(".bege-explorer-presets").append(button);
      });
      data.parameters.forEach((parameter, index) => {
        const field = document.createElement("fieldset");
        const legend = document.createElement("legend");
        legend.textContent = labels[parameter];
        field.append(legend);
        data.choices[parameter].forEach(value => {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = String(value);
          button.setAttribute("aria-label", `${names[parameter]} = ${value}`);
          button.addEventListener("click", () => { values[index] = value; draw(); });
          valueButtons.push({button, index, value});
          field.append(button);
        });
        root.querySelector(".bege-explorer-parameters").append(field);
      });
      compare.addEventListener("change", draw);
      wide.addEventListener("change", draw);
      root.querySelector("[data-reset]").addEventListener("click", () => {
        values = baseline.slice(); compare.checked = true; wide.checked = false; draw();
      });
      root.querySelector("[data-download]").addEventListener("click", () => {
        const current = data.curves[key(values)];
        const rows = ["u,p,n,sigma_p,sigma_n,pdf", ...data.x.map((x, i) => [x, ...values, current.pdf[i]].join(","))];
        const url = URL.createObjectURL(new Blob([rows.join("\n")], {type: "text/csv;charset=utf-8"}));
        const link = document.createElement("a");
        link.href = url;
        link.download = `bege-p${values[0]}-n${values[1]}-sp${values[2]}-sn${values[3]}.csv`;
        root.append(link); link.click(); link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
      root.querySelectorAll("input,button").forEach(node => { node.disabled = false; });
      draw();
      let lastWidth = root.clientWidth;
      if (window.ResizeObserver) {
        const observer = new ResizeObserver(() => {
          if (root.clientWidth !== lastWidth) { lastWidth = root.clientWidth; draw(); }
        });
        observer.observe(root);
      } else {
        window.addEventListener("resize", draw, {passive: true});
      }
      root.dataset.ready = "true";
    } catch (error) {
      root.dataset.ready = "error";
      root.querySelector(".bege-explorer-description").textContent = "The interactive settings could not load. Reload the page to try again; the worked plots below remain available.";
    }
  }
  function start() { document.querySelectorAll("[data-density-explorer]").forEach(initialize); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(start);
})();
