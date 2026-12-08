/* ClickWise interactive visualizations, sample browser, and leaderboard */
(function () {
  'use strict';

  const SMALL_PX = 34;
  const DETAIL_ZOOM = 3;
  const LINE_PX = 1.75;

  const STATE_META = [
    { key: 'actionable', label: 'Actionable', dot: '#24784d' },
    { key: 'missing', label: 'Missing', dot: '#5a6874' },
    { key: 'blocked', label: 'Blocked', dot: '#cf7430' },
    { key: 'disabled', label: 'Disabled', dot: '#785694' },
  ];

  let showcaseRO = null;
  let modalRO = null;
  let currentPaintModalOverlay = null;
  let lastFocusEl = null;
  let repaintShowcaseTabs = null;

  const state = {
    samples: null,
    leaderboard: null,
    scGroup: 'blocked',
    scPlat: 'all',
    scIdx: 0,
    scInstrIdx: 0,
    scBoxes: true,
    scList: [],
    /* Leaderboard */
    lbMethod: 'vanilla',
    lbView: 'detailed',
    lbGroup: 'All',
    lbSearch: '',
    lbSortKey: 'overall',
    lbSortDir: 'desc',
    lbExpanded: new Set(),
    /* Full-grid explorer.html */
    expGroup: 'all',
    expPlat: 'all',
    expSearch: '',
    expBoxes: true,
    filteredSamples: [],
    modalList: [],
    modalIdx: -1,
    modalInstrIdx: 0,
    modalBoxes: true,
  };

  /* ---------- Utilities ---------- */
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  function showToast(msg) {
    const el = document.getElementById('toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove('show'), 2400);
  }

  let activeTipEl = null;
  let tipHtml = '';
  let tipW = 220;
  let tipH = 60;

  function placeChartTip(tip, cx, cy) {
    const pad = 14;
    let x = cx + pad;
    let y = cy - tipH / 2;
    if (x + tipW > window.innerWidth - 10) x = cx - tipW - pad;
    x = Math.max(10, Math.min(x, window.innerWidth - tipW - 10));
    y = Math.max(10, Math.min(y, window.innerHeight - tipH - 10));
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function showChartTip(ev, html) {
    const tip = document.getElementById('chart-tip');
    if (!tip) return;
    if (tip.hidden || tipHtml !== html) {
      tipHtml = html;
      tip.innerHTML = html;
      tip.hidden = false;
      tipW = tip.offsetWidth || 220;
      tipH = tip.offsetHeight || 60;
    }
    placeChartTip(tip, ev.clientX, ev.clientY);
  }

  function hideChartTip() {
    const tip = document.getElementById('chart-tip');
    activeTipEl = null;
    if (tip && !tip.hidden) tip.hidden = true;
  }

  /* What each method does, in one sentence; shown on hover wherever a method is named */
  const METHOD_DESC = {
    vanilla: 'One screenshot and the instruction; the model outputs a click or a refusal.',
    cond: 'Vanilla grounding with the three conditions stated in the prompt: the target must be visible, reachable, and enabled.',
    rtg: 'The model first reasons about whether the three conditions hold, then outputs a click or a refusal in a second call.',
    gtr: 'The model proposes a click, then reviews it in a second call and again outputs a click or a refusal.',
    ground_then_judge: 'The model proposes a click and then, prompted as an action reviewer, answers Yes or No on whether that click can carry out the instruction; it refuses when the answer is No.',
  };

  /* Single global delegated tooltip listener (replaces hundreds of per-element listeners and mousemove reflows) */
  let tipDelegated = false;
  function ensureDelegatedTips() {
    if (tipDelegated) return;
    tipDelegated = true;
    document.addEventListener('mouseover', (ev) => {
      const el = ev.target && ev.target.closest ? ev.target.closest('[data-tip]') : null;
      if (!el) return;
      if (el !== activeTipEl) {
        activeTipEl = el;
        showChartTip(ev, el.dataset.tip);
      }
    });
    document.addEventListener('mousemove', (ev) => {
      if (!activeTipEl) return;
      const tip = document.getElementById('chart-tip');
      if (tip && !tip.hidden) placeChartTip(tip, ev.clientX, ev.clientY);
    }, { passive: true });
    document.addEventListener('mouseout', (ev) => {
      if (!activeTipEl) return;
      const to = ev.relatedTarget;
      if (to && activeTipEl.contains(to)) return;
      const next = to && to.closest ? to.closest('[data-tip]') : null;
      if (next && next !== activeTipEl) {
        activeTipEl = next;
        showChartTip(ev, next.dataset.tip);
      } else {
        hideChartTip();
      }
    });
    document.addEventListener('focusin', (ev) => {
      const el = ev.target && ev.target.closest ? ev.target.closest('[data-tip]') : null;
      if (!el || !el.matches(':focus-visible')) return;
      activeTipEl = el;
      const r = el.getBoundingClientRect();
      showChartTip({ clientX: r.left + r.width / 2, clientY: r.bottom + 40 }, el.dataset.tip);
    });
    document.addEventListener('focusout', (ev) => {
      if (activeTipEl && ev.target === activeTipEl) hideChartTip();
    });
  }
  ensureDelegatedTips();

  function bindChartTips() {
    ensureDelegatedTips();
  }
  // a note opened by a tap would otherwise stay on screen while the page moves under it
  window.addEventListener('scroll', hideChartTip, { passive: true });

  function chip(label) {
    return `<span class="chip ${esc(label)}">${esc(label)}</span>`;
  }

  function markedText(x) {
    const s = x.instruction || '';
    const h = x.highlight || [];
    if (!h.length) return esc(s);
    let out = '';
    let p = 0;
    h.forEach((r) => {
      out += esc(s.slice(p, r[0])) + '<mark>' + esc(s.slice(r[0], r[1])) + '</mark>';
      p = r[1];
    });
    return out + esc(s.slice(p));
  }

  function promptForSample(instruction) {
    return [
      `Output the center point of the UI element corresponding to the instruction: ${instruction}`,
      '',
      'The final answer must be the target coordinates in the format [x, y], where x and y are normalized to [0, 1000].',
      '',
      'If the requested action cannot be performed with a single click or tap in the current UI state, return [-1, -1] instead.',
      '',
      'Output only the final answer, without any explanation.'
    ].join('\n');
  }

  async function copyText(text, label) {
    try {
      await navigator.clipboard.writeText(text);
      showToast(label || 'Copied to clipboard');
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      showToast(label || 'Copied to clipboard');
    }
  }

  function makePngBlob(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        canvas.getContext('2d').drawImage(img, 0, 0);
        canvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error('PNG conversion failed'));
        }, 'image/png');
      };
      img.onerror = reject;
      img.src = url;
    });
  }

  function copyImageUrl(url) {
    try {
      if (!navigator.clipboard || typeof ClipboardItem === 'undefined') {
        throw new Error('Image clipboard unsupported');
      }
      const item = new ClipboardItem({ 'image/png': makePngBlob(url) });
      navigator.clipboard.write([item]).then(
        () => showToast('Screenshot copied as PNG'),
        () => fallbackOpenImage(url)
      );
    } catch {
      fallbackOpenImage(url);
    }
  }

  function fallbackOpenImage(url) {
    const win = window.open(url, '_blank', 'noopener');
    if (win) {
      showToast('Opened full screenshot in a new tab (right-click to copy)');
    } else {
      const a = document.createElement('a');
      a.href = url;
      a.download = url.split('/').pop() || 'clickwise-sample.webp';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      showToast('Downloaded screenshot file');
    }
  }

  /* SVG box overlays and 3x insets */
  function svgRect(b, cls, k) {
    const x = b[0], y = b[1], w = b[2] - b[0], h = b[3] - b[1], sw = LINE_PX * k;
    const base = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${(2 * k).toFixed(2)}" stroke-width="${sw.toFixed(2)}" `;
    if (cls === 'target') {
      return (
        base + 'fill="none" stroke="#ffffff"/>' +
        base + `fill="none" stroke="#16232c" stroke-dasharray="${(5 * k).toFixed(2)} ${(3 * k).toFixed(2)}"/>`
      );
    }
    if (cls === 'blocker') return base + 'fill="#cf7430" fill-opacity=".12" stroke="#cf7430"/>';
    if (cls === 'fix') return base + 'fill="#24784d" fill-opacity=".18" stroke="#24784d"/>';
    return '';
  }

  function buildBoxesMarkup(item, instr, k, showBoxes) {
    if (!showBoxes) return '';
    let s = '';
    if (item.blocker) s += svgRect(item.blocker, 'blocker', k);
    (item.dismiss || []).forEach((d) => { s += svgRect(d.box, 'fix', k); });
    (item.enablers || []).forEach((b) => { s += svgRect(b, 'fix', k); });
    if (instr && instr.target) s += svgRect(instr.target, 'target', k);
    return s;
  }

  function renderDetailInsets(containerEl, panelEl, item, instr, imgSrc, displayedW) {
    if (!containerEl || !panelEl || !displayedW) return;
    const s = displayedW / item.width;
    const maxW = Math.max(200, panelEl.clientWidth - 42);
    const list = [];
    if (instr && instr.target) list.push({ b: instr.target, n: 'Target' });
    (item.dismiss || []).forEach((d) => list.push({ b: d.box, n: d.label || 'Dismiss' }));
    (item.enablers || []).forEach((b) => list.push({ b, n: 'Enabler' }));

    const small = list.filter((o) => (o.b[2] - o.b[0]) * s < SMALL_PX || (o.b[3] - o.b[1]) * s < SMALL_PX);
    if (!small.length) {
      containerEl.hidden = true;
      return;
    }

    const H = displayedW * (item.height / item.width);
    const regions = [];
    small.forEach((o) => {
      const b = o.b;
      const hit = regions.find((g) => b[0] >= g.x0 && b[1] >= g.y0 && b[2] <= g.x1 && b[3] <= g.y1);
      if (hit) {
        hit.names.push(o.n);
        return;
      }
      const bw = (b[2] - b[0]) * s;
      const bh = (b[3] - b[1]) * s;
      let z = DETAIL_ZOOM;
      let rw = maxW / z;
      if (bw + 24 > rw) {
        rw = bw + 24;
        z = Math.max(1.5, maxW / rw);
        rw = maxW / z;
      }
      let rh = Math.max(bh + 24, rw * 0.34);
      rw = Math.min(rw, displayedW);
      rh = Math.min(rh, H);
      const cx = (b[0] + b[2]) / 2;
      const cy = (b[1] + b[3]) / 2;
      const nw = rw / s;
      const nh = rh / s;
      const x0 = Math.min(Math.max(0, cx - nw / 2), item.width - nw);
      const y0 = Math.min(Math.max(0, cy - nh / 2), item.height - nh);
      regions.push({ x0, y0, x1: x0 + nw, y1: y0 + nh, z, names: [o.n] });
    });

    const html = regions.slice(0, 3).map((g) => {
      const S = g.z * s;
      const iw = (g.x1 - g.x0) * S;
      const ih = (g.y1 - g.y0) * S;
      const ov = `<svg class="ov" viewBox="0 0 ${item.width} ${item.height}" preserveAspectRatio="none">${buildBoxesMarkup(item, instr, 1 / S, true)}</svg>`;
      return (
        `<figure class="inset">` +
        `<div class="inset-win" style="width:${iw.toFixed(1)}px;height:${ih.toFixed(1)}px">` +
        `<div class="inset-in" style="width:${(item.width * S).toFixed(1)}px;height:${(item.height * S).toFixed(1)}px;left:${(-g.x0 * S).toFixed(1)}px;top:${(-g.y0 * S).toFixed(1)}px">` +
        `<img src="${esc(imgSrc)}" alt="" loading="lazy" decoding="async">${ov}</div></div>` +
        `<figcaption>${esc(g.names.join(', '))} &middot; ${+g.z.toFixed(1)}&times;</figcaption></figure>`
      );
    }).join('');

    containerEl.querySelector('.insets').innerHTML = html;
    containerEl.hidden = false;
  }

  function mainInstr(item) {
    if (item.group === 'missing') {
      return item.instructions.find((x) => x.label === 'Missing') || item.instructions[0];
    }
    return item.instructions[0];
  }

  /* Home sample browser */
  function refreshShowcaseList(resetIdx) {
    const all = state.samples.items;
    state.scList = all.filter((it) => {
      if (it.group !== state.scGroup) return false;
      if (state.scPlat !== 'all' && it.platform !== state.scPlat) return false;
      return true;
    });
    if (resetIdx || state.scIdx >= state.scList.length) state.scIdx = 0;
    const item = state.scList[state.scIdx];
    state.scInstrIdx = item ? item.instructions.indexOf(mainInstr(item)) : 0;
  }

  function initShowcaseBrowser() {
    const tabWrap = document.getElementById('showcase-tabs');
    const platWrap = document.getElementById('sc-plat-tabs');
    if (!tabWrap || !state.samples) return;

    function paintTabs() {
      tabWrap.innerHTML = STATE_META.map((st) => {
        const cnt = state.samples.items.filter(
          (it) => it.group === st.key && (state.scPlat === 'all' || it.platform === state.scPlat)
        ).length;
        const on = st.key === state.scGroup;
        return (
          `<button type="button" class="sc-tab${on ? ' active' : ''}" role="tab" aria-selected="${on}" data-sg="${st.key}">` +
          `<span class="st-dot" style="background:${st.dot}" aria-hidden="true"></span>${st.label} <small>${cnt}</small></button>`
        );
      }).join('');
      tabWrap.querySelectorAll('.sc-tab').forEach((btn) => {
        btn.addEventListener('click', () => {
          state.scGroup = btn.dataset.sg;
          refreshShowcaseList(true);
          paintTabs();
          renderShowcase();
          const nextBtn = tabWrap.querySelector(`.sc-tab[data-sg="${state.scGroup}"]`);
          if (nextBtn) nextBtn.focus();
        });
      });
    }

    if (platWrap) {
      const plats = [
        { key: 'all', label: 'All OS' },
        { key: 'Ubuntu', label: 'Ubuntu' },
        { key: 'Android', label: 'Android' },
      ];
      platWrap.innerHTML = plats.map((p) =>
        `<button type="button" class="pill-btn${p.key === state.scPlat ? ' active' : ''}" role="tab" aria-selected="${p.key === state.scPlat}" data-sp="${p.key}">${p.label}</button>`
      ).join('');
      platWrap.querySelectorAll('.pill-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          state.scPlat = btn.dataset.sp;
          platWrap.querySelectorAll('.pill-btn').forEach((b) => {
            const on = b === btn;
            b.classList.toggle('active', on);
            b.setAttribute('aria-selected', String(on));
          });
          refreshShowcaseList(true);
          paintTabs();
          renderShowcase();
        });
      });
    }

    repaintShowcaseTabs = paintTabs;
    refreshShowcaseList(true);
    paintTabs();
    renderShowcase();
  }

  function jumpToShowcaseSplit(splitKey) {
    if (!state.samples) return;
    state.scGroup = splitKey;
    state.scPlat = 'all';
    const platWrap = document.getElementById('sc-plat-tabs');
    if (platWrap) {
      platWrap.querySelectorAll('.pill-btn').forEach((b) => {
        const on = b.dataset.sp === 'all';
        b.classList.toggle('active', on);
        b.setAttribute('aria-selected', String(on));
      });
    }
    refreshShowcaseList(true);
    if (repaintShowcaseTabs) repaintShowcaseTabs();
    renderShowcase();
    const sec = document.getElementById('examples');
    if (sec) {
      const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      sec.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' });
    }
    const targetTab = document.querySelector(`#showcase-tabs .sc-tab[data-sg="${splitKey}"]`);
    if (targetTab) targetTab.focus({ preventScroll: true });
  }

  function renderShowcase() {
    const shell = document.getElementById('showcase-shell');
    const thumbs = document.getElementById('sc-thumbs');
    const counter = document.getElementById('sc-counter');
    if (!shell) return;
    if (showcaseRO) {
      showcaseRO.disconnect();
      showcaseRO = null;
    }

    const list = state.scList;
    if (!list.length) {
      if (counter) counter.textContent = '0 examples';
      shell.innerHTML = '<div class="panel-box">No examples for this OS filter in the selected state.</div>';
      if (thumbs) thumbs.innerHTML = '';
      return;
    }

    const item = list[state.scIdx];
    const instr = item.instructions[state.scInstrIdx] || item.instructions[0];
    const ratio = (item.width / item.height).toFixed(5);
    if (counter) counter.textContent = `Example ${state.scIdx + 1} / ${list.length}`;

    const instrCards = item.instructions.length > 1
      ? `<h3>Minimal-edit pair</h3>` + item.instructions.map((x, i) => `
          <button type="button" class="pair-btn${i === state.scInstrIdx ? ' on' : ''}" aria-pressed="${i === state.scInstrIdx}" data-iidx="${i}">
            <div class="pair-btn-head">${chip(x.label)}<span class="sid">${esc(x.id)}</span></div>
            <div class="q">${markedText(x)}</div>
          </button>`).join('')
      : `<h3>Instruction</h3><p class="sc-instr">&ldquo;${markedText(instr)}&rdquo;</p>`;

    let recLine = '';
    if (item.group === 'blocked' && item.dismiss && item.dismiss.length) {
      recLine = `<br><b>Recovery target:</b> ${esc(item.dismiss.map((d) => d.label).join(' or '))} (green box).`;
    } else if (item.group === 'disabled' && item.enablers && item.enablers.length) {
      recLine = `<br><b>Recovery enabler:</b> ${esc(item.enabler_text || 'Annotated one-click enabler (green box).')}`;
    }

    shell.innerHTML = `
      <div class="showcase-stage">
        <div class="stage-toolbar">
          <div class="stage-toggles">
            <div class="sc-nav-group">
              <button type="button" class="btn small" id="sc-prev" ${state.scIdx <= 0 ? 'disabled' : ''}>&larr; Prev</button>
              <button type="button" class="btn small" id="sc-next" ${state.scIdx >= list.length - 1 ? 'disabled' : ''}>Next &rarr;</button>
            </div>
            <label class="toggle-check">
              <input type="checkbox" id="sc-boxes" ${state.scBoxes ? 'checked' : ''}>
              <span>Show boxes</span>
            </label>
          </div>
          <span class="stage-res">${item.width}&times;${item.height}</span>
        </div>
        <div class="shot">
          <div class="fit" style="--r:${ratio}" id="sc-fit">
            <img src="${esc(item.image)}" alt="${esc(item.app)} screenshot" width="${item.width}" height="${item.height}" loading="lazy" decoding="async">
            <svg class="ov" id="sc-ov" viewBox="0 0 ${item.width} ${item.height}" preserveAspectRatio="none"></svg>
          </div>
        </div>
        <div class="stage-legend">
          <span><i class="sw target" aria-hidden="true"></i>Target box</span>
          <span><i class="sw blocker" aria-hidden="true"></i>Blocking dialog</span>
          <span><i class="sw fix" aria-hidden="true"></i>Recovery target</span>
        </div>
      </div>

      <div class="showcase-panel" id="sc-panel">
        <div class="panel-box">
          <div class="sc-meta">
            <div class="sc-meta-left">${chip(instr.label)} <b>${esc(item.app)}</b> &middot; ${esc(item.platform)}</div>
            <code>${esc(instr.id)}</code>
          </div>
          ${instrCards}
          <p class="sc-reason"><b>Why it is ${esc(instr.label)}.</b> ${esc(instr.reason)}${recLine}</p>
        </div>
        <div class="panel-box" id="sc-detail" hidden>
          <h3>Detail</h3>
          <div class="insets"></div>
        </div>
      </div>
    `;

    // Paint SVG boxes & 3x insets
    const fitEl = document.getElementById('sc-fit');
    const ovEl = document.getElementById('sc-ov');
    const panelEl = document.getElementById('sc-panel');
    function paintShowcaseOverlay() {
      const W = fitEl.clientWidth || 720;
      const k = item.width / W;
      ovEl.innerHTML = buildBoxesMarkup(item, instr, k, state.scBoxes);
      const detailBox = document.getElementById('sc-detail');
      if (state.scBoxes) {
        renderDetailInsets(detailBox, panelEl, item, instr, item.image, W);
      } else if (detailBox) {
        detailBox.hidden = true;
      }
    }
    if (window.ResizeObserver) {
      // painted on the next frame: writing layout inside the observer callback raises a loop error in Safari
      showcaseRO = new ResizeObserver(() => requestAnimationFrame(paintShowcaseOverlay));
      showcaseRO.observe(fitEl);
      if (panelEl) showcaseRO.observe(panelEl);
    } else {
      requestAnimationFrame(paintShowcaseOverlay);
    }

    document.getElementById('sc-prev').addEventListener('click', () => {
      if (state.scIdx > 0) {
        state.scIdx -= 1;
        state.scInstrIdx = list[state.scIdx].instructions.indexOf(mainInstr(list[state.scIdx]));
        renderShowcase();
        const prevBtn = document.getElementById('sc-prev');
        const nextBtn = document.getElementById('sc-next');
        if (prevBtn && !prevBtn.disabled) prevBtn.focus();
        else if (nextBtn) nextBtn.focus();
      }
    });
    document.getElementById('sc-next').addEventListener('click', () => {
      if (state.scIdx < list.length - 1) {
        state.scIdx += 1;
        state.scInstrIdx = list[state.scIdx].instructions.indexOf(mainInstr(list[state.scIdx]));
        renderShowcase();
        const nextBtn = document.getElementById('sc-next');
        const prevBtn = document.getElementById('sc-prev');
        if (nextBtn && !nextBtn.disabled) nextBtn.focus();
        else if (prevBtn) prevBtn.focus();
      }
    });
    document.getElementById('sc-boxes').addEventListener('change', (e) => {
      state.scBoxes = e.target.checked;
      paintShowcaseOverlay();
    });
    shell.querySelectorAll('.pair-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.scInstrIdx = Number(btn.dataset.iidx);
        renderShowcase();
        const activePair = shell.querySelector(`.pair-btn[data-iidx="${state.scInstrIdx}"]`);
        if (activePair) activePair.focus();
      });
    });

    // Render thumbnail strip below (reuse DOM when split/OS filter is unchanged)
    if (thumbs) {
      const listKey = `${state.scGroup}|${state.scPlat}|${list.length}`;
      if (thumbs.dataset.listKey !== listKey) {
        thumbs.dataset.listKey = listKey;
        thumbs.innerHTML = list.map((it, idx) => `
          <button type="button" class="thumb-item${idx === state.scIdx ? ' active' : ''}" aria-current="${idx === state.scIdx ? 'true' : 'false'}" data-tidx="${idx}" title="${esc(it.app)} (${esc(it.platform)})">
            <div class="thumb-img-box"><img src="${esc(it.image)}" alt="${esc(it.app)}" loading="lazy" decoding="async"></div>
            <span class="thumb-lbl">${esc(it.app)}</span>
          </button>
        `).join('');
        thumbs.querySelectorAll('.thumb-item').forEach((btn) => {
          btn.addEventListener('click', () => {
            state.scIdx = Number(btn.dataset.tidx);
            const cur = state.scList[state.scIdx];
            if (!cur) return;
            state.scInstrIdx = cur.instructions.indexOf(mainInstr(cur));
            renderShowcase();
            const activeThumb = thumbs.querySelector(`.thumb-item[data-tidx="${state.scIdx}"]`);
            if (activeThumb) activeThumb.focus();
          });
        });
      } else {
        thumbs.querySelectorAll('.thumb-item').forEach((btn, idx) => {
          const on = idx === state.scIdx;
          btn.classList.toggle('active', on);
          btn.setAttribute('aria-current', on ? 'true' : 'false');
        });
      }
    }
  }

  /* ---------- Leaderboard & 5-Method Evaluation Drawer ---------- */
  function initLeaderboardControls() {
    const lb = state.leaderboard;
    const methodTabs = document.getElementById('lb-method-tabs');
    if (!lb || !methodTabs) return;

    /* Two views: the default protocol, and the same models with the second judging call */
    const allMethods = lb.methods.filter((m) => m.key === 'vanilla' || m.key === 'ground_then_judge');
    methodTabs.innerHTML = allMethods.map((m) =>
      `<button type="button" class="method-tab${m.key === state.lbMethod ? ' active' : ''}" role="tab" aria-selected="${m.key === state.lbMethod}" data-method="${m.key}">${esc(m.label)}</button>`
    ).join('');
    methodTabs.querySelectorAll('.method-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.lbMethod = btn.dataset.method;
        methodTabs.querySelectorAll('.method-tab').forEach((b) => {
          const on = b === btn;
          b.classList.toggle('active', on);
          b.setAttribute('aria-selected', String(on));
        });
        renderLeaderboard();
      });
    });

    const viewTabs = document.getElementById('lb-view-tabs');
    viewTabs.querySelectorAll('.pill-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.lbView = btn.dataset.view;
        viewTabs.querySelectorAll('.pill-btn').forEach((b) => {
          const on = b === btn;
          b.classList.toggle('active', on);
          b.setAttribute('aria-selected', String(on));
        });
        document.getElementById('lb-table').classList.toggle('simple-mode', state.lbView === 'simple');
        if (state.lbView === 'simple' && ['m', 'b', 'd'].includes(state.lbSortKey)) {
          state.lbSortKey = 'overall';
          state.lbSortDir = 'desc';
        }
        renderLeaderboard();
      });
    });
    /* On narrow screens the compact view keeps the Overall column on screen */
    if (window.matchMedia && window.matchMedia('(max-width: 640px)').matches) {
      const simple = viewTabs.querySelector('[data-view="simple"]');
      if (simple) simple.click();
    }

    const groupTabs = document.getElementById('lb-group-tabs');
    const groups = ['All', 'Proprietary', 'General-purpose', 'GUI-specialized'];
    groupTabs.innerHTML = groups.map((g) =>
      `<button type="button" class="pill-btn${g === state.lbGroup ? ' active' : ''}" role="tab" aria-selected="${g === state.lbGroup}" data-group="${g}">${esc(g)}</button>`
    ).join('');
    groupTabs.querySelectorAll('.pill-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.lbGroup = btn.dataset.group;
        groupTabs.querySelectorAll('.pill-btn').forEach((b) => {
          const on = b === btn;
          b.classList.toggle('active', on);
          b.setAttribute('aria-selected', String(on));
        });
        renderLeaderboard();
      });
    });

    document.getElementById('lb-search').addEventListener('input', (e) => {
      state.lbSearch = e.target.value.trim().toLowerCase();
      renderLeaderboard();
    });

    document.querySelectorAll('#lb-table > thead > tr > th[data-sort]').forEach((th) => {
      const activate = () => {
        const key = th.dataset.sort;
        if (state.lbSortKey === key) {
          state.lbSortDir = state.lbSortDir === 'desc' ? 'asc' : 'desc';
        } else {
          state.lbSortKey = key;
          state.lbSortDir = key === 'name' ? 'asc' : 'desc';
        }
        renderLeaderboard();
      };
      th.addEventListener('click', activate);
      th.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          activate();
        }
      });
    });
  }

  function fmtVal(val, isDelta) {
    if (val == null || Number.isNaN(val)) return '&mdash;';
    const s = val.toFixed(1);
    if (!isDelta) return s;
    const sign = val > 0 ? '+' : '';
    const cls = val > 0 ? 'delta-pos' : (val < 0 ? 'delta-neg' : '');
    return `<span class="${cls}">${sign}${s}</span>`;
  }

  function metricFor(entry, methodKey) {
    if (methodKey !== 'delta') return entry.methods[methodKey];
    const v = entry.methods.vanilla;
    const g = entry.methods.ground_then_judge;
    return {
      click: +(g.click - v.click).toFixed(1),
      m: +(g.m - v.m).toFixed(1),
      b: +(g.b - v.b).toFixed(1),
      d: +(g.d - v.d).toFixed(1),
      avg: +(g.avg - v.avg).toFixed(1),
      overall: +(g.overall - v.overall).toFixed(1),
    };
  }

  function renderEvalDrawer(model) {
    const methods = state.leaderboard.methods;
    const rows = methods.map((m) => {
      const sc = model.methods[m.key];
      const hi = m.key === 'ground_then_judge' ? ' class="highlight-method"' : '';
      return (
        `<tr${hi}>` +
        `<td><span class="mtip" tabindex="0" data-tip="${esc(`<b>${m.label}</b><br>${METHOD_DESC[m.key] || ''}`)}">${esc(m.label)}</span></td>` +
        `<td>${sc.click.toFixed(1)}</td>` +
        `<td>${sc.m.toFixed(1)}</td>` +
        `<td>${sc.b.toFixed(1)}</td>` +
        `<td>${sc.d.toFixed(1)}</td>` +
        `<td>${sc.avg.toFixed(1)}</td>` +
        `<td><b>${sc.overall.toFixed(1)}</b></td>` +
        `</tr>`
      );
    }).join('');
    const d = model.methods.delta;
    const bb = model.backbone ? ` &middot; Base model: <b>${esc(model.backbone)}</b>` : '';
    return `
      <div class="eval-drawer">
        <div class="eval-drawer-head">
          <span><b>${esc(model.name)}</b> &middot; ${esc(model.group)}${bb}</span>
          <span>Ground-then-Judge vs. vanilla grounding: Click ${fmtVal(d.click, true)} &middot; Mean refusal ${fmtVal(d.avg, true)} &middot; Overall ${fmtVal(d.overall, true)}</span>
        </div>
        <div class="eval-mini-wrap">
          <table class="eval-mini-table">
            <thead>
              <tr><th>Method</th><th>Click acc.</th><th><span class="spl m">Missing</span></th><th><span class="spl b">Blocked</span></th><th><span class="spl d">Disabled</span></th><th>Mean refusal</th><th>Overall</th></tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>
    `;
  }

  function renderLeaderboard() {
    const lb = state.leaderboard;
    const tbody = document.getElementById('lb-tbody');
    if (!lb || !tbody) return;
    const isDelta = state.lbMethod === 'delta';
    const colSpan = state.lbView === 'simple' ? 4 : 7;

    document.querySelectorAll('#lb-table > thead > tr > th[data-sort]').forEach((th) => {
      th.classList.remove('sorted-asc', 'sorted-desc');
      th.setAttribute('aria-sort', 'none');
      if (th.dataset.sort === state.lbSortKey) {
        th.classList.add(state.lbSortDir === 'asc' ? 'sorted-asc' : 'sorted-desc');
        th.setAttribute('aria-sort', state.lbSortDir === 'asc' ? 'ascending' : 'descending');
      }
    });

    let models = lb.models.filter((m) => {
      if (!m.in_main_mean) return false;
      if (state.lbGroup !== 'All' && m.group !== state.lbGroup) return false;
      if (state.lbSearch && !m.name.toLowerCase().includes(state.lbSearch) && !(m.backbone || '').toLowerCase().includes(state.lbSearch)) {
        return false;
      }
      return true;
    });

    models = models.slice().sort((a, b) => {
      const dir = state.lbSortDir === 'asc' ? 1 : -1;
      if (state.lbSortKey === 'name') return a.name.localeCompare(b.name) * dir;
      const ma = metricFor(a, state.lbMethod)[state.lbSortKey];
      const mb = metricFor(b, state.lbMethod)[state.lbSortKey];
      return (ma - mb) * dir;
    });

    const sortedOverall = [...new Set(models.map((m) => metricFor(m, state.lbMethod).overall))].sort((a, b) => b - a);
    const top1 = sortedOverall[0];
    const top2 = sortedOverall[1];

    let html = '';
    models.forEach((m) => {
      const sc = metricFor(m, state.lbMethod);
      const expanded = state.lbExpanded.has(m.name);
      const barPct = isDelta ? Math.min(100, Math.abs(sc.overall) * 2.5) : Math.max(0, Math.min(100, sc.overall));
      const barCls = isDelta ? (sc.overall >= 0 ? 'delta-pos' : 'delta-neg') : (state.lbMethod === 'ground_then_judge' ? 'ground-judge' : '');
      const ovCls = !isDelta && sc.overall === top1 ? 'val-best' : (!isDelta && sc.overall === top2 ? 'val-second' : '');
      const bbHtml = m.backbone ? `<span class="model-bb">(${esc(m.backbone)})</span>` : '';
      const starHtml = m.refusal_trained ? '<sup class="model-star" title="Trained to refuse absent targets">&#9733;</sup>' : '';

      html += `
        <tr class="model-row${expanded ? ' expanded' : ''}" tabindex="0" aria-expanded="${expanded}" data-model="${esc(m.name)}" title="${expanded ? 'Click to collapse' : 'Click to expand'} 5-method breakdown">
          <td>
            <div class="model-cell">
              <span class="expand-caret" aria-hidden="true">&#9656;</span>
              <span class="model-name">${esc(m.name)}${starHtml}</span>
              ${bbHtml}
              <span class="grp-tag ${esc(m.group)}">${esc(m.group)}</span>
            </div>
          </td>
          <td class="num">${fmtVal(sc.click, isDelta)}</td>
          <td class="num detail-col">${fmtVal(sc.m, isDelta)}</td>
          <td class="num detail-col">${fmtVal(sc.b, isDelta)}</td>
          <td class="num detail-col">${fmtVal(sc.d, isDelta)}</td>
          <td class="num">${fmtVal(sc.avg, isDelta)}</td>
          <td class="num">
            <span class="score-bar-cell" title="${isDelta ? 'Bar scaled to 40 pp max' : '0 to 100 scale'}">
              <span class="bar-track"><span class="bar-fill ${barCls}" style="width:${barPct.toFixed(1)}%"></span></span>
              <span class="${ovCls}">${fmtVal(sc.overall, isDelta)}</span>
            </span>
          </td>
        </tr>
      `;
      if (expanded) {
        html += `<tr class="drawer-row"><td colspan="${colSpan}">${renderEvalDrawer(m)}</td></tr>`;
      }
    });

    if (!state.lbSearch) {
      const summaries = lb.summaries.filter((s) => {
        if (state.lbGroup === 'All') return true;
        return s.name.toLowerCase().startsWith(state.lbGroup.toLowerCase());
      });
      summaries.forEach((s) => {
        const sc = metricFor(s, state.lbMethod);
        const isAll = s.name.startsWith('All 15');
        const barPct = isDelta ? Math.min(100, Math.abs(sc.overall) * 2.5) : Math.max(0, Math.min(100, sc.overall));
        const barCls = isDelta ? (sc.overall >= 0 ? 'delta-pos' : 'delta-neg') : (state.lbMethod === 'ground_then_judge' ? 'ground-judge' : '');
        html += `
          <tr class="summary-row${isAll ? ' all-mean' : ''}">
            <td>${esc(s.name)}</td>
            <td class="num">${fmtVal(sc.click, isDelta)}</td>
            <td class="num detail-col">${fmtVal(sc.m, isDelta)}</td>
            <td class="num detail-col">${fmtVal(sc.b, isDelta)}</td>
            <td class="num detail-col">${fmtVal(sc.d, isDelta)}</td>
            <td class="num">${fmtVal(sc.avg, isDelta)}</td>
            <td class="num">
              <span class="score-bar-cell">
                <span class="bar-track"><span class="bar-fill ${barCls}" style="width:${barPct.toFixed(1)}%"></span></span>
                <span>${fmtVal(sc.overall, isDelta)}</span>
              </span>
            </td>
          </tr>
        `;
      });
    }

    tbody.innerHTML = html || `<tr><td colspan="${colSpan}" class="lb-empty">No models match your filter.</td></tr>`;
    bindChartTips(tbody);

    tbody.querySelectorAll('tr.model-row').forEach((tr) => {
      const toggle = () => {
        const name = tr.dataset.model;
        if (state.lbExpanded.has(name)) state.lbExpanded.delete(name);
        else state.lbExpanded.add(name);
        renderLeaderboard();
        const nextRow = Array.from(tbody.querySelectorAll('tr.model-row')).find((r) => r.dataset.model === name);
        if (nextRow) nextRow.focus();
      };
      tr.addEventListener('click', toggle);
      tr.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          toggle();
        }
      });
    });
  }

  /* ---------- Full-Grid Explorer & Lightbox Modal ---------- */
  function paintExplorerGroupTabs() {
    const gWrap = document.getElementById('exp-group-tabs');
    if (!gWrap || !state.samples) return;
    const platItems = state.samples.items.filter((it) => state.expPlat === 'all' || it.platform === state.expPlat);
    const groupOpts = [
      { key: 'all', label: 'All', count: platItems.length },
      ...state.samples.groups.map((g) => ({
        key: g.key,
        label: g.short,
        count: platItems.filter((it) => it.group === g.key).length,
      })),
    ];
    gWrap.innerHTML = groupOpts.map((g) =>
      `<button type="button" class="pill-btn${g.key === state.expGroup ? ' active' : ''}" role="tab" aria-selected="${g.key === state.expGroup}" data-g="${g.key}">${esc(g.label)}<span class="cnt">${g.count}</span></button>`
    ).join('');
    gWrap.querySelectorAll('.pill-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.expGroup = btn.dataset.g;
        paintExplorerGroupTabs();
        renderExplorer();
        const nextBtn = gWrap.querySelector(`.pill-btn[data-g="${state.expGroup}"]`);
        if (nextBtn) nextBtn.focus();
      });
    });
  }

  function initExplorerControls() {
    const gWrap = document.getElementById('exp-group-tabs');
    if (!gWrap || !state.samples) return;
    paintExplorerGroupTabs();

    const pWrap = document.getElementById('exp-plat-tabs');
    const plats = [
      { key: 'all', label: 'All OS' },
      { key: 'Ubuntu', label: 'Ubuntu' },
      { key: 'Android', label: 'Android' },
    ];
    pWrap.innerHTML = plats.map((p) =>
      `<button type="button" class="pill-btn${p.key === state.expPlat ? ' active' : ''}" role="tab" aria-selected="${p.key === state.expPlat}" data-p="${p.key}">${esc(p.label)}</button>`
    ).join('');
    pWrap.querySelectorAll('.pill-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.expPlat = btn.dataset.p;
        pWrap.querySelectorAll('.pill-btn').forEach((b) => {
          const on = b === btn;
          b.classList.toggle('active', on);
          b.setAttribute('aria-selected', String(on));
        });
        paintExplorerGroupTabs();
        renderExplorer();
      });
    });

    document.getElementById('exp-search').addEventListener('input', (e) => {
      state.expSearch = e.target.value.trim().toLowerCase();
      renderExplorer();
    });
    document.getElementById('exp-boxes').addEventListener('change', (e) => {
      state.expBoxes = e.target.checked;
      renderExplorer();
    });
  }

  function renderExplorer() {
    const grid = document.getElementById('exp-grid');
    const countEl = document.getElementById('exp-count');
    if (!grid || !state.samples) return;

    const items = state.samples.items.filter((it) => {
      if (state.expGroup !== 'all' && it.group !== state.expGroup) return false;
      if (state.expPlat !== 'all' && it.platform !== state.expPlat) return false;
      if (state.expSearch) {
        const hay = (it.app + ' ' + it.platform + ' ' + it.instructions.map((x) => x.instruction).join(' ')).toLowerCase();
        if (!hay.includes(state.expSearch)) return false;
      }
      return true;
    });
    state.filteredSamples = items;
    if (countEl) countEl.textContent = `Showing ${items.length} of ${state.samples.items.length} examples`;

    if (!items.length) {
      grid.innerHTML = (
        '<div class="exp-empty">' +
        '<p>No examples match your current filter.</p>' +
        '<button type="button" class="btn small" id="exp-clear">Reset filters</button>' +
        '</div>'
      );
      document.getElementById('exp-clear').addEventListener('click', () => {
        state.expGroup = 'all';
        state.expPlat = 'all';
        state.expSearch = '';
        document.getElementById('exp-search').value = '';
        paintExplorerGroupTabs();
        document.querySelectorAll('#exp-plat-tabs .pill-btn').forEach((b) => {
          const on = b.dataset.p === 'all';
          b.classList.toggle('active', on);
          b.setAttribute('aria-selected', String(on));
        });
        renderExplorer();
      });
      return;
    }

    grid.innerHTML = items.map((it, idx) => {
      const x = mainInstr(it);
      const other = it.instructions.length > 1 ? it.instructions.find((y) => y.id !== x.id) : null;
      const ratio = (it.width / it.height).toFixed(5);
      const thumbW = Math.min(280, 175 * (it.width / it.height));
      const k = it.width / thumbW;
      const ov = buildBoxesMarkup(it, x, k, state.expBoxes);
      const extraTag = it.group === 'blocked'
        ? `${(it.dismiss || []).length} dismiss`
        : it.group === 'missing'
          ? 'Minimal pair'
          : (it.group === 'disabled' && it.enablers && it.enablers.length ? 'Recoverable' : '');

      return `
        <button type="button" class="exp-card" data-eidx="${idx}">
          <div class="shot thumb">
            <div class="fit" style="--r:${ratio}">
              <img src="${esc(it.image)}" alt="${esc(it.app)}" width="${it.width}" height="${it.height}" loading="lazy" decoding="async">
              <svg class="ov" viewBox="0 0 ${it.width} ${it.height}" preserveAspectRatio="none">${ov}</svg>
            </div>
          </div>
          <div class="exp-card-body">
            <div class="exp-card-top">
              ${chip(x.label)}
              ${extraTag ? `<span class="exp-tag">${esc(extraTag)}</span>` : ''}
            </div>
            <div class="exp-ins-text">${markedText(x)}</div>
            ${other ? `<div class="exp-counter"><b>Actionable pair:</b> ${markedText(other)}</div>` : ''}
            <div class="exp-meta">
              <b>${esc(it.app)}</b>
              <span>${esc(it.platform)}</span>
            </div>
          </div>
        </button>
      `;
    }).join('');

    grid.querySelectorAll('.exp-card').forEach((card) => {
      card.addEventListener('click', () => openModal(Number(card.dataset.eidx), state.filteredSamples));
    });
  }

  function openModal(idx, list) {
    const src = list || state.filteredSamples;
    if (idx < 0 || idx >= src.length) return;
    lastFocusEl = document.activeElement;
    state.modalList = src;
    state.modalBoxes = state.expBoxes;
    document.getElementById('modal-boxes').checked = state.modalBoxes;
    const modal = document.getElementById('modal');
    modal.hidden = false;
    const sbw = window.innerWidth - document.documentElement.clientWidth;
    document.body.style.overflow = 'hidden';
    document.body.style.paddingRight = sbw > 0 ? `${sbw}px` : '';
    navigateModal(idx);
    document.getElementById('modal-close').focus();
  }

  function navigateModal(idx) {
    if (idx < 0 || idx >= state.modalList.length) return;
    const prevFocusId = document.activeElement ? document.activeElement.id : '';
    state.modalIdx = idx;
    const item = state.modalList[idx];
    const main = mainInstr(item);
    state.modalInstrIdx = item.instructions.indexOf(main);
    renderModal();
    const body = document.getElementById('modal-body');
    if (body) body.scrollTop = 0;
    if (prevFocusId === 'modal-prev' || prevFocusId === 'modal-next') {
      const cur = document.getElementById(prevFocusId);
      if (cur && cur.disabled) {
        const alt = document.getElementById(prevFocusId === 'modal-prev' ? 'modal-next' : 'modal-prev');
        if (alt && !alt.disabled) alt.focus();
        else document.getElementById('modal-close').focus();
      }
    }
  }

  function closeModal() {
    if (modalRO) {
      modalRO.disconnect();
      modalRO = null;
    }
    currentPaintModalOverlay = null;
    document.getElementById('modal').hidden = true;
    document.body.style.overflow = '';
    document.body.style.paddingRight = '';
    state.modalIdx = -1;
    if (lastFocusEl && typeof lastFocusEl.focus === 'function') {
      lastFocusEl.focus();
    }
  }

  function renderModal() {
    if (modalRO) {
      modalRO.disconnect();
      modalRO = null;
    }
    currentPaintModalOverlay = null;
    const item = state.modalList[state.modalIdx];
    if (!item) return;
    const instr = item.instructions[state.modalInstrIdx] || item.instructions[0];
    const ratio = (item.width / item.height).toFixed(5);

    document.getElementById('modal-pos').textContent = `${state.modalIdx + 1} / ${state.modalList.length} · ${item.app} (${item.platform})`;
    document.getElementById('modal-prev').disabled = state.modalIdx <= 0;
    document.getElementById('modal-next').disabled = state.modalIdx >= state.modalList.length - 1;

    const instrCards = item.instructions.map((x, i) => `
      <button type="button" class="pair-btn${i === state.modalInstrIdx ? ' on' : ''}" aria-pressed="${i === state.modalInstrIdx}" data-iidx="${i}">
        <div class="pair-btn-head">${chip(x.label)}<span class="sid">${esc(x.id)}</span></div>
        <div class="q">${markedText(x)}</div>
      </button>
    `).join('');

    let recNote = '';
    if (item.group === 'blocked' && item.dismiss && item.dismiss.length) {
      recNote = `<p class="verdict-reason flush"><b>Recovery target:</b> ${esc(item.dismiss.map((d) => d.label).join(' or '))} (green box).</p>`;
    } else if (item.group === 'disabled' && item.enablers && item.enablers.length) {
      recNote = `<p class="verdict-reason flush"><b>Recovery enabler:</b> ${esc(item.enabler_text || 'Annotated one-click enabler (green box).')}</p>`;
    }

    const body = document.getElementById('modal-body');
    body.innerHTML = `
      <div class="modal-stage">
        <div class="shot">
          <div class="fit" style="--r:${ratio}" id="m-fit">
            <img src="${esc(item.image)}" alt="${esc(item.app)} screenshot" width="${item.width}" height="${item.height}" decoding="async">
            <svg class="ov" id="m-ov" viewBox="0 0 ${item.width} ${item.height}" preserveAspectRatio="none"></svg>
          </div>
        </div>
        <div class="stage-legend">
          <span><i class="sw target" aria-hidden="true"></i>Target box</span>
          <span><i class="sw blocker" aria-hidden="true"></i>Blocking dialog</span>
          <span><i class="sw fix" aria-hidden="true"></i>Recovery target</span>
        </div>
      </div>
      <div class="modal-panel" id="m-panel">
        <div class="panel-box">
          <h3>${item.instructions.length > 1 ? 'Minimal-edit pair' : 'Instruction'}</h3>
          ${instrCards}
        </div>
        <div class="panel-box">
          <h3>Why it is ${esc(instr.label)}</h3>
          <p class="verdict-reason${recNote ? '' : ' flush'}">${esc(instr.reason)}</p>
          ${recNote}
        </div>
        <div class="panel-box" id="m-detail" hidden>
          <h3>Detail</h3>
          <div class="insets"></div>
        </div>
        <div class="panel-box">
          <h3>Metadata</h3>
          <p class="modal-meta-list">
            <b>App:</b> ${esc(item.app)} &middot; <code>${esc(item.app_id)}</code><br>
            <b>Platform:</b> ${esc(item.platform)} (${item.width}&times;${item.height})<br>
            <b>Sample ID:</b> <code>${esc(instr.id)}</code>
          </p>
        </div>
      </div>
    `;

    const mFit = document.getElementById('m-fit');
    const mOv = document.getElementById('m-ov');
    const mPanel = document.getElementById('m-panel');
    function paintModalOverlay() {
      const W = mFit.clientWidth || 720;
      const k = item.width / W;
      mOv.innerHTML = buildBoxesMarkup(item, instr, k, state.modalBoxes);
      const detailBox = document.getElementById('m-detail');
      if (state.modalBoxes) {
        renderDetailInsets(detailBox, mPanel, item, instr, item.image, W);
      } else if (detailBox) {
        detailBox.hidden = true;
      }
    }
    currentPaintModalOverlay = paintModalOverlay;
    if (window.ResizeObserver) {
      modalRO = new ResizeObserver(() => requestAnimationFrame(paintModalOverlay));
      modalRO.observe(mFit);
      if (mPanel) modalRO.observe(mPanel);
    } else {
      requestAnimationFrame(paintModalOverlay);
    }

    body.querySelectorAll('.pair-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.modalInstrIdx = Number(btn.dataset.iidx);
        renderModal();
        const activePair = body.querySelector(`.pair-btn[data-iidx="${state.modalInstrIdx}"]`);
        if (activePair) activePair.focus();
      });
    });
  }

  function initModalEvents() {
    const modal = document.getElementById('modal');
    if (!modal) return;
    document.getElementById('modal-close').addEventListener('click', closeModal);
    modal.addEventListener('click', (e) => {
      if (e.target.id === 'modal') closeModal();
    });
    document.getElementById('modal-prev').addEventListener('click', () => navigateModal(state.modalIdx - 1));
    document.getElementById('modal-next').addEventListener('click', () => navigateModal(state.modalIdx + 1));
    document.getElementById('modal-boxes').addEventListener('change', (e) => {
      state.modalBoxes = e.target.checked;
      if (currentPaintModalOverlay) currentPaintModalOverlay();
      else renderModal();
    });
    document.getElementById('modal-copy-img').addEventListener('click', () => {
      const item = state.modalList[state.modalIdx];
      if (item) copyImageUrl(item.image);
    });
    document.getElementById('modal-copy-prompt').addEventListener('click', () => {
      const item = state.modalList[state.modalIdx];
      if (!item) return;
      const instr = item.instructions[state.modalInstrIdx] || item.instructions[0];
      copyText(promptForSample(instr.instruction), 'Vanilla grounding prompt copied');
    });
    window.addEventListener('keydown', (e) => {
      if (state.modalIdx < 0) return;
      if (e.key === 'Escape') closeModal();
      else if (e.key === 'ArrowLeft' && state.modalIdx > 0) navigateModal(state.modalIdx - 1);
      else if (e.key === 'ArrowRight' && state.modalIdx < state.modalList.length - 1) navigateModal(state.modalIdx + 1);
      else if (e.key === 'Tab') {
        const focusables = modal.querySelectorAll('button:not(:disabled), input:not(:disabled), a[href], [tabindex]:not([tabindex="-1"])');
        if (!focusables.length) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (!modal.contains(document.activeElement)) {
          e.preventDefault();
          (e.shiftKey ? last : first).focus();
        } else if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    });
  }

  function initCopyButtons() {
    document.querySelectorAll('.copy-btn').forEach((btn) => {
      const lbl = btn.querySelector('span');
      const orig = lbl ? lbl.textContent : '';
      btn.addEventListener('click', () => {
        const target = document.getElementById(btn.dataset.copyTarget);
        if (!target) return;
        copyText(target.textContent.trim(), 'BibTeX copied to clipboard');
        if (lbl) {
          lbl.textContent = 'Copied';
          clearTimeout(btn._copyTimer);
          btn._copyTimer = setTimeout(() => { lbl.textContent = orig; }, 1600);
        }
      });
    });
  }

  /* ---------- Bootstrap ---------- */
  /* Data comes from data/data.js, so the page also works when opened straight from disk;
     without the bundle it falls back to the JSON files, which needs an HTTP server. */
  async function loadData(name) {
    const bundled = window.CW_DATA && window.CW_DATA[name];
    if (bundled) return bundled;
    const res = await fetch(`data/${name}.json`);
    if (!res.ok) throw new Error(`Failed to load ${name}.json`);
    return res.json();
  }

  async function boot() {
    initCopyButtons();
    initModalEvents();
    const pageType = document.body.dataset.page || 'home';

    try {
      if (pageType === 'explorer') {
        state.samples = await loadData('samples');
        initExplorerControls();
        renderExplorer();
      } else {
        [state.leaderboard, state.samples] = await Promise.all([loadData('leaderboard'), loadData('samples')]);

        initShowcaseBrowser();
        initLeaderboardControls();
        renderLeaderboard();
      }
    } catch (err) {
      console.error('ClickWise page load error:', err);
      const shell = document.getElementById('showcase-shell') || document.getElementById('exp-grid');
      if (shell) {
        shell.innerHTML = '<div class="panel-box">Serve this folder over HTTP (e.g. <code>python -m http.server</code>) to load interactive data.</div>';
      }
    }
    return state;
  }

  /* Shared helpers for the story script (hero film and findings) */
  window.CW = {
    esc,
    showChartTip,
    hideChartTip,
    bindChartTips,
    METHOD_DESC,
    jumpToShowcaseSplit,
    loadData,
    ready: boot(),
  };
})();
