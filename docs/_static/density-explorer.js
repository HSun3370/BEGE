/* Densities with both scales positive are evaluated by the Python package;
   a single component (one scale zero) is a centered gamma density from SciPy. */
(() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const labels = {p: "p · good-environment shape", n: "n · bad-environment shape",
    sigma_p: "σp · good-environment scale", sigma_n: "σn · bad-environment scale"};
  const names = {p: "p", n: "n", sigma_p: "sigma_p", sigma_n: "sigma_n"};
  const defaultNote = "The vertical axis rescales with your selection. The curves show a finite part of the unbounded support.";
  let counter = 0;
  function svgNode(tag, attributes, text) {
    const node = document.createElementNS(NS, tag);
    Object.entries(attributes || {}).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  const fmt = value => String(Number(value.toPrecision(10)));
  async function initialize(root) {
    if (root.dataset.ready) return;
    root.dataset.ready = "loading";
    try {
      const response = await fetch(root.dataset.source);
      if (!response.ok) throw new Error("PDF settings could not be loaded");
      const data = await response.json();
      const start = data.presets[0].values.slice();
      let values = start.slice();
      const key = a => a.join(":");
      const clipId = `bege-explorer-clip-${++counter}`;
      const svg = root.querySelector("svg");
      const compare = root.querySelector("[data-compare]");
      const wide = root.querySelector("[data-wide]");
      const download = root.querySelector("[data-download]");
      const status = root.querySelector(".bege-explorer-status");
      const note = root.querySelector(".bege-explorer-note");
      const presetButtons = [];
      const valueButtons = [];
      // The selected setting: a BEGE density, one component alone, or nothing.
      function lookup(v) {
        const [p, n, sp, sn] = v;
        if (sp > 0 && sn > 0) return {kind: "bege", ...data.curves[key(v)]};
        if (sp > 0) return {kind: "good", shape: p, scale: sp, at: -p * sp, ...data.components[`good:${p}:${sp}`]};
        if (sn > 0) return {kind: "bad", shape: n, scale: sn, at: n * sn, ...data.components[`bad:${n}:${sn}`]};
        return null;
      }
      function python(current, limit) {
        const [p, n, sp, sn] = values;
        const head = `import numpy as np\n`;
        if (!current) return "";
        if (current.kind === "good") return `${head}from scipy import stats\n\n# Good-environment shock alone: u = sigma_p * (G_p - p)\nu = np.linspace(-${limit}, ${limit}, 1201)\npdf = stats.gamma.pdf(u, a=${p}, loc=-${fmt(p * sp)}, scale=${sp})`;
        if (current.kind === "bad") return `${head}from scipy import stats\n\n# Bad-environment shock alone: u = -sigma_n * (G_n - n)\nu = np.linspace(-${limit}, ${limit}, 1201)\npdf = stats.gamma.pdf(-u, a=${n}, loc=-${fmt(n * sn)}, scale=${sn})`;
        return `${head}import bege_current.api as bg\n\nu = np.linspace(-${limit}, ${limit}, 1201)\npdf = bg.bege_pdf(\n    u, p=${p}, n=${n},\n    sigma_p=${sp}, sigma_n=${sn},\n)`;
      }
      function draw() {
        const current = lookup(values);
        const preset = data.presets.find(p => key(p.values) === key(values));
        let description = preset ? preset.description : "Custom combination: each parameter has the value selected above. The mean remains zero.";
        if (!current) description = "Both scales are zero, so the shock is identically zero. Choose a positive scale for at least one component.";
        else if (!preset && current.kind === "good") description = "σn = 0: the good-environment component alone, a centered gamma variable with a long right tail. The bad-environment shape n plays no role.";
        else if (!preset && current.kind === "bad") description = "σp = 0: the bad-environment component alone, a centered gamma variable with a long left tail. The good-environment shape p plays no role.";
        root.querySelector(".bege-explorer-description").textContent = description;
        presetButtons.forEach(({button, preset: p}) => button.setAttribute("aria-pressed", String(key(p.values) === key(values))));
        valueButtons.forEach(({button, index, value}) => button.setAttribute("aria-pressed", String(values[index] === value)));
        root.querySelectorAll("[data-moment]").forEach(node => {
          const value = current ? current.moments[node.dataset.moment] : NaN;
          node.textContent = Number.isFinite(value) ? (Math.abs(value) < .00005 ? 0 : value).toFixed(4) : "—";
        });
        const limit = wide.checked ? 12 : 6;
        const positions = data.x.map((x, i) => ({x, i})).filter(p => Math.abs(p.x) <= limit);
        const variance = current ? current.moments.variance : NaN;
        const normal = x => Math.exp(-x * x / (2 * variance)) / Math.sqrt(2 * Math.PI * variance);
        const showNormal = compare.checked && current;
        // A component with shape below one is unbounded at its lower end: scale the
        // axis on the rest of the curve and cut the spike at the top of the chart.
        const singular = current && current.kind !== "bege" && current.shape < 1;
        let maximum = 0;
        positions.forEach(({x, i}) => {
          if (!current) return;
          const y = current.pdf[i];
          if (y === null || (singular && Math.abs(x - current.at) < 0.25 * current.scale)) return;
          maximum = Math.max(maximum, y);
        });
        if (showNormal) maximum = Math.max(maximum, normal(0));
        const ymax = (maximum || 1) * 1.12;
        const chartWidth = Math.max(300, Math.round(svg.getBoundingClientRect().width || 840));
        const chartHeight = chartWidth < 450 ? 350 : 400;
        svg.setAttribute("viewBox", `0 0 ${chartWidth} ${chartHeight}`);
        const margin = {left: 52, right: 16, top: 18, bottom: 54};
        const width = chartWidth - margin.left - margin.right;
        const height = chartHeight - margin.top - margin.bottom;
        const X = x => margin.left + (x + limit) / (2 * limit) * width;
        const Y = y => margin.top + height - Math.min(y, 1.5 * ymax) / ymax * height;
        const group = svgNode("g", {"data-plot": ""});
        const clip = svgNode("clipPath", {id: clipId});
        clip.append(svgNode("rect", {x: margin.left, y: margin.top - 2, width, height: height + 2}));
        const defs = svgNode("defs");
        defs.append(clip);
        group.append(defs);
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
        function curve(y, className) {
          const d = positions.map(({x, i}, j) => {
            const value = y(x, i);
            return `${j ? "L" : "M"}${X(x).toFixed(2)},${Y(value === null ? Infinity : value).toFixed(2)}`;
          }).join(" ");
          group.append(svgNode("path", {d, class: className, fill: "none", "clip-path": `url(#${clipId})`, "vector-effect": "non-scaling-stroke"}));
        }
        if (showNormal) curve(x => normal(x), "bege-chart-baseline");
        if (current) curve((x, i) => current.pdf[i], "bege-chart-selected");
        group.append(svgNode("text", {x: margin.left+width/2, y: chartHeight-7, "text-anchor": "middle", class: "bege-chart-label"}, "Shock u"));
        group.append(svgNode("text", {transform: `translate(15,${margin.top+height/2}) rotate(-90)`, "text-anchor": "middle", class: "bege-chart-label"}, "Density"));
        const previous = svg.querySelector("[data-plot]");
        if (previous) previous.remove();
        svg.append(group);
        root.querySelector(".bege-legend-baseline").hidden = !showNormal;
        root.querySelector(".bege-legend-selected").hidden = !current;
        if (singular) {
          const symbol = current.kind === "good" ? "p" : "n";
          const side = current.kind === "good" ? "−pσp" : "nσn";
          note.textContent = `With ${symbol} < 1 the density is unbounded at u = ${side} = ${fmt(current.at).replace("-", "−")}; the chart cuts the curve at the top.`;
        } else {
          note.textContent = defaultNote;
        }
        const setting = data.parameters.map((p, i) => `${names[p]}=${values[i]}`).join(", ");
        status.textContent = `${preset ? preset.label : "Custom setting"}: ${setting}.`;
        svg.querySelector("desc").textContent = current
          ? `PDF for ${setting}. Variance ${current.moments.variance.toFixed(4)}, skewness ${current.moments.skewness.toFixed(4)}, kurtosis ${current.moments.kurtosis.toFixed(4)}.`
          : `No density for ${setting}: both scales are zero.`;
        root.querySelector(".bege-explorer-code code").textContent = python(current, limit);
        download.disabled = !current;
        root.dataset.setting = key(values);
      }
      const groups = new Map();
      data.presets.forEach(preset => {
        const name = preset.group || "";
        if (!groups.has(name)) {
          const row = document.createElement("div");
          row.className = "bege-preset-group";
          row.setAttribute("role", "group");
          if (name) {
            row.setAttribute("aria-label", name);
            const label = document.createElement("span");
            label.className = "bege-preset-label";
            label.textContent = name;
            row.append(label);
          }
          root.querySelector(".bege-explorer-presets").append(row);
          groups.set(name, row);
        }
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = preset.label;
        button.addEventListener("click", () => { values = preset.values.slice(); draw(); });
        presetButtons.push({button, preset});
        groups.get(name).append(button);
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
        values = start.slice(); compare.checked = true; wide.checked = false; draw();
      });
      download.addEventListener("click", () => {
        const current = lookup(values);
        if (!current) return;
        const rows = ["u,p,n,sigma_p,sigma_n,pdf", ...data.x.map((x, i) => [x, ...values, current.pdf[i] === null ? "inf" : current.pdf[i]].join(","))];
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
      root.querySelector(".bege-explorer-description").textContent = "The interactive settings could not load. Reload the page to try again.";
    }
  }
  function start() { document.querySelectorAll("[data-density-explorer]").forEach(initialize); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(start);
})();
