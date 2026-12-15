/* Doodle layer for the COALAI site. Everything here is decoration: no data, no claims. */
(() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const INK = "#151A17", GOLD = "#B8935A", GOLD2 = "#D9BC8A", BROWN = "#7A5C2C", SAGE = "#8FA58A", PAPER = "#F6F3EC";

  // hand-drawn wobble: three displacement filters, swapped a few times a second
  document.body.insertAdjacentHTML("beforeend",
    `<svg width="0" height="0" style="position:absolute" aria-hidden="true">${[1, 2, 3].map((i) =>
      `<filter id="wob${i}" x="-6%" y="-6%" width="112%" height="112%"><feTurbulence type="fractalNoise" baseFrequency=".02" numOctaves="2" seed="${i * 9}"/><feDisplacementMap in="SourceGraphic" scale="4"/></filter>`).join("")}</svg>`);
  if (!reduce) { let b = 1; document.body.dataset.b = 1; setInterval(() => { b = b % 3 + 1; document.body.dataset.b = b; }, 190); }

  // path helpers
  const pl = (p) => "M" + p.map((q) => q[0] + " " + q[1]).join("L");
  const pth = (p) => {
    let d = `M${p[0][0]} ${p[0][1]}`;
    for (let i = 1; i < p.length - 1; i++) d += `Q${p[i][0]} ${p[i][1]} ${(p[i][0] + p[i + 1][0]) / 2} ${(p[i][1] + p[i + 1][1]) / 2}`;
    const l = p[p.length - 1]; return d + `L${l[0]} ${l[1]}`;
  };
  const dr = (d, col = INK, w = 4, delay = 0, dur = 1) =>
    `<path class="dr" pathLength="1" d="${d}" stroke="${col}" stroke-width="${w}" style="--d:${delay}s;--t:${dur}s"/>`;
  const put = (host, html, style = "", cls = "") => {
    const el = document.createElement("div"); el.className = "dd " + cls; el.style.cssText = style; el.innerHTML = html;
    host.appendChild(el); return el;
  };

  // scribble underline under every highlighted word
  const scribble = (em, delay = 0) => {
    const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    s.setAttribute("class", "ul"); s.setAttribute("viewBox", "0 0 200 20"); s.setAttribute("preserveAspectRatio", "none"); s.setAttribute("aria-hidden", "true");
    s.innerHTML = dr(pth([[3, 12], [50, 7], [100, 13], [150, 7], [197, 11]]), GOLD, 3.2, delay, .9).replace("<path", '<path vector-effect="non-scaling-stroke"') +
                  dr(pth([[14, 17], [70, 13], [125, 18], [182, 14]]), GOLD2, 2.4, delay + .35, .7).replace("<path", '<path vector-effect="non-scaling-stroke"');
    em.appendChild(s);
  };
  $$("h2 em.it").forEach((e) => scribble(e, .5));
  $$(".hero h1 em.it").forEach((e) => scribble(e, 1.6));

  // sparkle
  const spark = (sz, col = GOLD, delay = 0) =>
    `<svg width="${sz}" height="${sz}" viewBox="-12 -12 24 24" class="tw">${[[-9, 0, 9, 0], [0, -9, 0, 9], [-5.5, -5.5, 5.5, 5.5], [-5.5, 5.5, 5.5, -5.5]].map((l, i) =>
      dr(`M${l[0]} ${l[1]}L${l[2]} ${l[3]}`, col, i < 2 ? 2.4 : 1.6, delay + i * .12, .4)).join("")}</svg>`;

  // the character: "wave" (one arm waving) or "cheer" (both up, hopping)
  const char = (v = "wave") => {
    const up = v === "cheer";
    const aL = up ? [[82, 128], [56, 92], [48, 52]] : [[82, 128], [62, 164], [58, 196]];
    const aR = up ? [[138, 128], [164, 92], [172, 52]] : [[138, 128], [170, 100], [180, 64]];
    const hair = [[[92, 33], [84, 12]], [[106, 27], [104, 3]], [[121, 27], [127, 5]], [[134, 35], [147, 16]]];
    return `<svg viewBox="0 0 220 300" class="chr" aria-hidden="true"><g class="${up ? "hop" : "bob"}">
      <path d="M84 124L144 122L148 206L80 206Z" fill="${GOLD2}"/>
      ${dr(pl([[78, 118], [138, 118], [142, 200], [74, 200], [78, 118]]), INK, 4, .1, .6)}
      ${dr(pth([[96, 200], [93, 246], [90, 286]]), INK, 4, .5, .4)}${dr(pth([[124, 200], [127, 246], [130, 286]]), INK, 4, .55, .4)}
      ${dr(pl([[90, 286], [68, 286]]), INK, 4, .8, .2)}${dr(pl([[130, 286], [152, 286]]), INK, 4, .85, .2)}
      ${dr(pth(aL), INK, 4, .7, .5)}<circle cx="${aL[2][0]}" cy="${aL[2][1]}" r="6.5" fill="${INK}"/>
      <g class="${up ? "" : "wave"}">${dr(pth(aR), INK, 4, .75, .5)}<circle cx="${aR[2][0]}" cy="${aR[2][1]}" r="6.5" fill="${INK}"/></g>
      <circle cx="110" cy="72" r="44" fill="${PAPER}"/>
      <circle class="dr" pathLength="1" cx="110" cy="72" r="44" stroke="${INK}" stroke-width="4" transform="rotate(-100 110 72)" style="--d:0s;--t:.8s"/>
      ${hair.map((h, i) => dr(pl(h), INK, 3.6, .8 + i * .08, .25)).join("")}
      <circle class="eye" cx="94" cy="68" r="4.6" fill="${INK}"/><circle class="eye" cx="126" cy="68" r="4.6" fill="${INK}"/>
      ${dr(pth(up ? [[88, 86], [110, 108], [132, 86]] : [[93, 88], [110, 100], [127, 88]]), INK, 4, 1.1, .35)}
    </g></svg>`;
  };

  // spend curve that climbs, then hits a hard ceiling
  const curve = () => `<svg width="360" height="250" viewBox="0 0 380 270" aria-hidden="true">
      ${dr(pl([[10, 54], [372, 54]]), INK, 5, .1, .8)}
      ${dr(pth([[10, 252], [90, 246], [150, 222], [190, 162], [222, 102], [240, 60]]), GOLD, 5.5, .5, 1.5)}
      ${[-1, 0, 1].map((s, i) => dr(pl([[240 + s * 26, 34], [240 + s * 40, 8]]), INK, 3.4, 2 + i * .1, .25)).join("")}
      <g transform="translate(240 54)">${spark(34, BROWN, 1.9).replace("<svg", '<svg x="-17" y="-17"')}</g>
      <text class="dol" x="120" y="226" font-size="34" style="animation-delay:0s">$</text>
      <text class="dol" x="170" y="190" font-size="30" style="animation-delay:1.1s">$</text>
      <text class="dol" x="205" y="140" font-size="28" style="animation-delay:2.2s">$</text></svg>`;

  /* ---------- placements ---------- */

  // HERO: note + arrow by the buttons, character peeking over the product window, sparkles
  const cta = $(".hero .cta"); if (cta) {
    cta.style.position = "relative";
    put(cta, `<span class="hw" style="--d:2s;--r:-5deg;font-size:30px;right:0;top:-12px">start here!</span>
      <svg width="86" height="60" viewBox="0 0 86 60" style="position:absolute;right:-6px;top:22px">${dr(pth([[6, 6], [30, 4], [58, 18], [78, 46]]), GOLD, 3.4, 2.5, .6)}${dr(pl([[66, 42], [79, 49], [84, 34]]), GOLD, 3.4, 3, .25)}</svg>`,
      "right:calc(50% + 235px);top:0;width:0;height:0", "dd-big");
  }
  const stage = $("#stage"); if (stage) {
    put(stage, char("wave"), "right:7%;top:-124px;width:150px;z-index:1", "dd-big");
    put(stage, `<span class="hw" style="--d:2.6s;--r:4deg;font-size:30px;left:0;top:0">hi!</span>`, "right:calc(7% + 150px);top:-118px", "dd-big");
  }
  const hh = $(".hero-head"); if (hh) {
    put(hh, spark(34, GOLD, .8), "left:6%;top:26px", "dd-big");
    put(hh, spark(24, BROWN, 1.1), "right:7%;top:96px", "dd-big");
    put(hh, spark(20, GOLD, 1.4), "left:12%;top:300px", "dd-big");
  }

  // PRODUCT: the spend curve that stops at a ceiling
  const tw = $("#tour .wrap"); if (tw) {
    tw.style.position = "relative";
    put(tw, curve() + `<span class="hw" style="--d:2.3s;--r:-6deg;font-size:34px;left:18px;top:-6px">hard stop!</span>`, "right:20px;top:-30px;width:360px", "dd-big");
  }

  // STATUS: a tick on the one thing that is live-tested
  const live = $(".status-grid .glass"); if (live) {
    put(live, `<svg width="46" height="40" viewBox="0 0 46 40">${dr(pth([[5, 22], [17, 34], [41, 5]]), "#5E8C63", 5, .2, .6)}</svg>`, "right:26px;top:22px");
  }

  // DEVELOPER: waving character, greeting, ring around the name
  const dw = $("#developer .wrap"); if (dw) {
    dw.style.position = "relative";
    put(dw, char("wave"), "right:70px;top:-188px;width:140px", "dd-big");
    put(dw, `<span class="hw" style="--d:1.4s;--r:-6deg;font-size:34px;right:228px;top:-168px">hi, I'm Aryan!</span>
      <svg width="70" height="46" viewBox="0 0 70 46" style="position:absolute;right:178px;top:-120px">${dr(pth([[4, 6], [30, 2], [52, 14], [64, 38]]), GOLD, 3.4, 1.9, .5)}${dr(pl([[52, 34], [64, 41], [68, 26]]), GOLD, 3.4, 2.3, .2)}</svg>`,
      "left:0;top:0;width:100%;height:0", "dd-big");
    put(dw, spark(30, GOLD, 1), "left:-4px;top:-20px", "dd-big");
    put(dw, spark(22, BROWN, 1.3), "right:300px;top:-10px", "dd-big");
  }
  const dn = $(".dev-name"); if (dn) {
    dn.style.position = "relative"; dn.style.display = "table";
    const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    s.setAttribute("class", "ul"); s.setAttribute("viewBox", "0 0 300 80"); s.setAttribute("preserveAspectRatio", "none"); s.setAttribute("aria-hidden", "true");
    s.style.cssText = "left:-5%;width:110%;top:-8%;bottom:auto;height:116%";
    s.innerHTML = dr(pth([[150, 6], [40, 14], [8, 40], [60, 70], [160, 74], [262, 62], [292, 34], [230, 10], [120, 8], [70, 16]]), GOLD, 3, 1, 1.4).replace("<path", '<path vector-effect="non-scaling-stroke"');
    dn.appendChild(s);
  }

  // RUN LOCALLY: cheering character and a note
  const fw = $(".final .wrap"); if (fw) {
    fw.style.position = "relative";
    put(fw, char("cheer"), "right:-10px;top:250px;width:128px", "dd-big");
    put(fw, `<span class="hw" style="--d:1s;--r:-5deg;font-size:30px;left:0;top:0">copy,<br>paste,<br>done!</span>`, "left:-4px;top:290px", "dd-big");
    put(fw, spark(30, GOLD, .6), "right:150px;top:226px", "dd-big");
    put(fw, spark(22, BROWN, .9), "left:100px;top:200px", "dd-big");
  }

  // floating marks in the margins of other sections
  const floats = [
    ["#name .wrap", spark(30, GOLD), "right:-20px;top:20px"],
    ["#features .wrap", `<svg width="90" height="30" viewBox="0 0 90 30">${dr(pth([[4, 18], [20, 6], [36, 24], [52, 6], [68, 24], [86, 10]]), GOLD, 3.4, .3, 1)}</svg>`, "right:10px;top:10px"],
    ["#features .wrap", spark(24, BROWN), "left:-30px;top:250px"],
    ["#flow .wrap", `<svg width="70" height="70" viewBox="0 0 70 70">${dr(pth([[35, 6], [62, 28], [50, 60], [18, 56], [8, 28], [34, 12], [52, 22]]), GOLD, 3.2, .3, 1.1)}</svg>`, "right:-20px;top:-10px"],
    ["#cases .wrap", spark(28, GOLD), "left:46%;top:-12px"],
    ["#live .wrap", `<svg width="100" height="46" viewBox="0 0 100 46">${dr(pth([[4, 40], [30, 10], [58, 30], [96, 4]]), GOLD, 3.4, .3, 1)}${dr(pl([[82, 2], [96, 4], [92, 18]]), GOLD, 3.4, 1.2, .25)}</svg>`, "right:20px;top:20px"],
    ["#status .wrap", spark(26, BROWN), "right:-24px;top:-10px"],
  ];
  floats.forEach(([sel, html, st]) => { const h = $(sel); if (h) { h.style.position = h.style.position || "relative"; put(h, html, st, "fl dd-big"); } });

  // draw things when they scroll into view
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
  }), { threshold: .35 });
  $$(".dd, .ul").forEach((el) => io.observe(el));
})();
