/* ClickWise story layer: hero film, scroll reveals, and findings figures (home page only) */
(function () {
  'use strict';

  const CW = window.CW;
  if (!CW || document.body.dataset.page !== 'home') return;

  const esc = CW.esc;
  const reduced = Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  const ease = (p) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
  /* Quartic ease-in-out for cinematic zero-jerk camera zoom */
  const easeCam = (p) => (p < 0.5 ? 8 * p * p * p * p : 1 - Math.pow(-2 * p + 2, 4) / 2);
  const fmt1 = (v) => Number(v).toFixed(1);

  const IMG_W = 1920;
  const IMG_H = 1080;
  const ASPECT = 16 / 9;
  const WIDE = { x: IMG_W / 2, y: IMG_H / 2, w: IMG_W };

  /* The running example: one Blocked test sample (Firefox), shown in the film and in Findings 3-5 */
  const BLOCKED_IMG = 'assets/figures/screen_blocked.webp';
  const BLOCKED_CAM = { x: 790, y: 520, w: 900 };
  const BLOCKED_DIALOG = [801, 516, 1187, 688];
  const CONTACTS_CAM = { x: 520, y: 500, w: 780 };

  /* ---------- Timeline: a pausable clock that fires cues and drives tweens ---------- */
  class Timeline {
    constructor(opts) {
      this.onEnd = (opts && opts.onEnd) || null;
      this.onProgress = (opts && opts.onProgress) || null;
      this.cues = [];
      this.active = [];
      this.idx = 0;
      this.t = 0;
      this.dur = 0;
      this.playing = false;
      this.raf = 0;
      this.last = 0;
      this.tick = this.tick.bind(this);
    }

    load(cues, dur) {
      this.pause();
      this.cues = cues.slice().sort((a, b) => a.at - b.at);
      this.active = [];
      this.idx = 0;
      this.t = 0;
      this.dur = dur;
      if (this.onProgress) this.onProgress(0);
    }

    get ended() { return this.dur > 0 && this.t >= this.dur; }

    play() {
      if (this.playing || this.ended || !this.cues.length) return;
      this.playing = true;
      this.last = performance.now();
      this.raf = requestAnimationFrame(this.tick);
    }

    pause() {
      this.playing = false;
      if (this.raf) cancelAnimationFrame(this.raf);
      this.raf = 0;
    }

    step(dt) {
      this.t += dt;
      while (this.idx < this.cues.length && this.cues[this.idx].at <= this.t) {
        const cue = this.cues[this.idx++];
        if (cue.dur) {
          if (cue.start) cue.start();
          this.active.push(cue);
        } else {
          cue.run();
        }
      }
      this.active = this.active.filter((cue) => {
        const p = clamp01((this.t - cue.at) / cue.dur);
        const fn = cue.ease || ease;
        cue.tween(fn(p), p);
        return p < 1;
      });
      if (this.onProgress) this.onProgress(clamp01(this.t / this.dur));
    }

    tick(now) {
      if (!this.playing) return;
      const dt = Math.min(64, Math.max(0, now - this.last));
      this.last = now;
      this.step(dt);
      if (this.t >= this.dur) {
        this.playing = false;
        this.raf = 0;
        if (this.onEnd) this.onEnd();
        return;
      }
      this.raf = requestAnimationFrame(this.tick);
    }

    /* Jump to the final frame (reduced motion, or skipping ahead) */
    finish() {
      this.pause();
      this.step(this.dur + 1 - this.t);
    }
  }

  /* Shared ResizeObserver across all screen stages (avoids redundant observers & layout reads) */
  const SCREEN_RESIZE_CB = new WeakMap();
  const SCREEN_RO = window.ResizeObserver
    ? new ResizeObserver((entries) => {
        for (const entry of entries) {
          const cb = SCREEN_RESIZE_CB.get(entry.target);
          if (cb) cb(entry.contentRect.width, entry.contentRect.height);
        }
      })
    : null;

  /* ---------- Screen: GPU-composited screenshot camera with SVG boxes/dots and HTML tags/cursor ---------- */
  function createScreen(host, opts) {
    const imgLoad = opts.eager ? 'loading="eager" fetchpriority="high"' : 'loading="lazy"';
    host.innerHTML =
      `<div class="scr${opts.zoomable ? ' zoomable' : ''}">` +
      `<div class="scr-stage"><img class="scr-img" src="${esc(opts.img)}" alt="${esc(opts.alt || 'Screenshot')}" width="${IMG_W}" height="${IMG_H}" ${imgLoad} decoding="async" draggable="false"></div>` +
      `<svg class="scr-svg" viewBox="0 0 ${IMG_W} ${IMG_H}" preserveAspectRatio="xMidYMid slice" aria-hidden="true">` +
      `<g class="scr-g-box"></g><g class="scr-g-dots"></g>` +
      `</svg>` +
      `<div class="scr-html" aria-hidden="true"></div>` +
      `</div>`;
    const root = $('.scr', host);
    const stage = $('.scr-stage', host);
    const imgEl = $('.scr-img', host);
    const svg = $('.scr-svg', host);
    const gBox = $('.scr-g-box', svg);
    const gDots = $('.scr-g-dots', svg);
    const html = $('.scr-html', host);
    const cam = { x: WIDE.x, y: WIDE.y, w: WIDE.w };
    let rootW = root.clientWidth;
    let rootH = root.clientHeight;

    function measure() {
      const w = root.clientWidth;
      const h = root.clientHeight;
      if (w > 0 && h > 0) { rootW = w; rootH = h; }
    }
    function pct(x, y) {
      const h = cam.w / ASPECT;
      return {
        left: ((x - (cam.x - cam.w / 2)) / cam.w) * 100,
        top: ((y - (cam.y - h / 2)) / h) * 100,
      };
    }
    function placeEl(el) {
      const x = Number(el.dataset.x);
      const y = Number(el.dataset.y);
      if (el.dataset.gpu === '1') {
        if (rootW <= 0 || rootH <= 0) measure();
        const h = cam.w / ASPECT;
        const wPx = rootW || 760;
        const hPx = rootH || (wPx / ASPECT);
        const px = ((x - (cam.x - cam.w / 2)) / cam.w) * wPx;
        const py = ((y - (cam.y - h / 2)) / h) * hPx;
        el.style.transform = `translate3d(${px.toFixed(2)}px, ${py.toFixed(2)}px, 0)`;
        return;
      }
      const p = pct(x, y);
      el.style.left = `${p.left.toFixed(3)}%`;
      el.style.top = `${p.top.toFixed(3)}%`;
    }
    function applyStage() {
      if (rootW <= 0 || rootH <= 0) measure();
      const h = cam.w / ASPECT;
      const wPx = rootW || 760;
      const hPx = rootH || (wPx / ASPECT);
      const sx = wPx / cam.w;
      const sy = hPx / h;
      const tx = -(cam.x - cam.w / 2) * sx;
      const ty = -(cam.y - h / 2) * sy;
      stage.style.transform = `translate3d(${tx.toFixed(3)}px, ${ty.toFixed(3)}px, 0) scale(${sx.toFixed(6)}, ${sy.toFixed(6)})`;
    }
    function syncSvg() {
      const h = cam.w / ASPECT;
      svg.setAttribute('viewBox', `${(cam.x - cam.w / 2).toFixed(2)} ${(cam.y - h / 2).toFixed(2)} ${cam.w.toFixed(2)} ${h.toFixed(2)}`);
    }
    function setCam(c, fast) {
      cam.x = c.x; cam.y = c.y; cam.w = c.w;
      applyStage();
      if (!fast || gBox.childElementCount || gDots.childElementCount) syncSvg();
      if (html.childElementCount) $$('[data-x]', html).forEach(placeEl);
    }
    /* Perspective-consistent logarithmic camera zoom (Van Wijk & Nuij trajectory) */
    function camTween(to) {
      let from = null;
      return {
        ease: easeCam,
        start() {
          measure();
          from = { x: cam.x, y: cam.y, w: cam.w };
        },
        tween(e, rawP) {
          if (!from) from = { x: cam.x, y: cam.y, w: cam.w };
          const w = from.w * Math.pow(to.w / from.w, e);
          const k = (w / from.w) * (1 - e);
          setCam({
            x: to.x + (from.x - to.x) * k,
            y: to.y + (from.y - to.y) * k,
            w,
          }, rawP < 1);
        },
      };
    }
    function addBox(b, cls, pad) {
      const g = pad || 0;
      const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      r.setAttribute('x', b[0] - g);
      r.setAttribute('y', b[1] - g);
      r.setAttribute('width', b[2] - b[0] + 2 * g);
      r.setAttribute('height', b[3] - b[1] + 2 * g);
      r.setAttribute('rx', 7);
      r.setAttribute('class', `scr-box ${cls}`);
      gBox.appendChild(r);
      requestAnimationFrame(() => r.classList.add('on'));
      return r;
    }
    function addDot(x, y, cls, camW, tip) {
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      c.setAttribute('cx', x);
      c.setAttribute('cy', y);
      c.setAttribute('r', ((camW || cam.w) * 0.0052).toFixed(2));
      c.setAttribute('class', `scr-dot ${cls}`);
      if (tip) c.dataset.tip = tip;
      gDots.appendChild(c);
      requestAnimationFrame(() => c.classList.add('on'));
      return c;
    }
    function addHtml(x, y, cls, inner, gpu) {
      const el = document.createElement('div');
      el.className = cls;
      el.dataset.x = x;
      el.dataset.y = y;
      if (gpu) el.dataset.gpu = '1';
      el.innerHTML = inner || '';
      html.appendChild(el);
      placeEl(el);
      requestAnimationFrame(() => el.classList.add('on'));
      return el;
    }
    const CURSOR_SVG = '<svg viewBox="0 0 24 24" width="24" height="24"><path d="M4 2.5 4 19.2 8.6 15.2 11.7 22 14.6 20.7 11.6 14 17.6 13.6Z"/></svg>';
    function addCursor(x, y, cls) { return addHtml(x, y, `scr-cursor ${cls || ''}`, CURSOR_SVG, true); }
    function moveTween(el, to) {
      let from = null;
      return {
        start() {
          measure();
          from = { x: Number(el.dataset.x), y: Number(el.dataset.y) };
        },
        tween(p) {
          if (!from) from = { x: Number(el.dataset.x), y: Number(el.dataset.y) };
          el.dataset.x = from.x + (to[0] - from.x) * p;
          el.dataset.y = from.y + (to[1] - from.y) * p;
          placeEl(el);
        },
      };
    }
    function press(el) {
      el.classList.remove('press');
      void el.offsetWidth;
      el.classList.add('press');
    }
    function ripple(x, y, cls) { return addHtml(x, y, `scr-ripple ${cls || ''}`); }
    /* Tags near the left or right edge anchor to that side so they never leave the frame */
    function tag(x, y, cls, text, align) {
      const p = pct(x, y).left;
      const anchor = align === 'center' ? '' : (align === 'start' ? ' a-start' : (align === 'end' ? ' a-end' : (p < 24 ? ' a-start' : (p > 76 ? ' a-end' : ''))));
      return addHtml(x, y, `scr-tag ${cls || ''}${anchor}`, esc(text));
    }
    function clear() {
      gBox.innerHTML = '';
      gDots.innerHTML = '';
      html.innerHTML = '';
      root.classList.remove('dim-dots', 'shake');
    }
    /* Clear transient dots/tags/cursor while keeping static target & blocker boxes rock-steady */
    function clearOverlay() {
      gDots.innerHTML = '';
      html.innerHTML = '';
      root.classList.remove('dim-dots', 'shake');
    }
    function setImage(src) { if (imgEl.getAttribute('src') !== src) imgEl.setAttribute('src', src); }
    function shake() {
      root.classList.remove('shake');
      void root.offsetWidth;
      root.classList.add('shake');
    }

    const onResize = (w, h) => {
      if (w > 0 && h > 0) {
        if (Math.abs(w - rootW) < 0.25 && Math.abs(h - rootH) < 0.25) return;
        rootW = w; rootH = h;
      } else {
        measure();
      }
      applyStage();
      if (html.childElementCount) $$('[data-x]', html).forEach(placeEl);
    };
    if (SCREEN_RO) {
      SCREEN_RESIZE_CB.set(root, onResize);
      SCREEN_RO.observe(root);
    } else {
      window.addEventListener('resize', () => onResize(0, 0));
    }

    setCam(opts.cam || WIDE, false);
    return { root, svg, gDots, cam, setCam, camTween, addBox, addDot, addHtml, addCursor, moveTween, press, ripple, tag, clear, clearOverlay, setImage, shake };
  }

  /* ---------- Model strip: one dot per model, filled = click, ring = refuse, green = right, red = wrong ---------- */
  const GROUPS = [
    { key: 'Proprietary', short: 'Proprietary' },
    { key: 'General-purpose', short: 'General-purpose' },
    { key: 'GUI-specialized', short: 'GUI-specialized' },
  ];

  /* decide(model) -> { d: 'click' | 'refuse' | null, ok: bool, note: string } */
  function stripHtml(models, decide, opts) {
    const o = opts || {};
    let click = 0, refuse = 0, i = 0;
    const groups = GROUPS.map((g) => {
      const dots = models.filter((m) => m.group === g.key).map((m) => {
        const r = decide(m);
        if (!r || !r.d) return '';
        if (r.d === 'click') click += 1; else refuse += 1;
        const tip = `<b>${esc(m.name)}</b>${m.star ? ' &#9733;' : ''}<br>${esc(r.note || (r.d === 'click' ? 'Clicks' : 'Refuses'))}`;
        return `<i class="md ${r.d} ${r.ok ? 'ok' : 'bad'}" style="--i:${i++}" data-m="${esc(m.name)}" data-tip="${esc(tip)}"></i>`;
      }).join('');
      if (!dots) return '';
      return `<span class="mg"><span class="mg-dots">${dots}</span>${o.labels === false ? '' : `<span class="mg-l">${g.short}</span>`}</span>`;
    }).join('');
    return { html: `<div class="strip${o.compact ? ' compact' : ''}">${groups}</div>`, click, refuse, n: click + refuse };
  }

  function countHtml(res, clickWord, tones) {
    const cCls = tones && tones.click ? ` ${tones.click}` : '';
    const rCls = tones && tones.refuse ? ` ${tones.refuse}` : '';
    return `<span class="cnt-click${cCls}"><b>${res.click}</b> ${clickWord || 'click'}</span><span class="cnt-sep">&middot;</span><span class="cnt-refuse${rCls}"><b>${res.refuse}</b> refuse</span>`;
  }

  /* ---------- Hero numbers: the 15 dots are the 15 models ---------- */
  function initHeroModels(lb) {
    const host = $('.hs-groups');
    const num = host && $('.hstat-v', host.closest('.hstat'));
    if (!host || !num) return;
    const IDLE = 'Select a dot';
    const out = document.createElement('span');
    out.className = 'hs-readout';
    out.setAttribute('aria-live', 'polite');
    out.innerHTML = `<em>${IDLE}</em>`;
    num.classList.add('has-readout');
    num.appendChild(out);
    [['prop', 'Proprietary'], ['gen', 'General-purpose'], ['gui', 'GUI-specialized']].forEach(([cls, key]) => {
      const row = $(`.hs-grp.${cls} .hs-dots`, host);
      if (!row) return;
      const ms = lb.models.filter((m) => m.group === key).sort((a, b) => b.methods.vanilla.overall - a.methods.vanilla.overall);
      row.removeAttribute('aria-hidden');
      row.setAttribute('role', 'group');
      row.setAttribute('aria-label', `${key} models`);
      row.innerHTML = ms.map((m) => {
        const note = m.backbone
          ? `${m.backbone}${m.refusal_trained ? ' \u00b7 refusal-trained' : ''}`
          : '';
        return `<button type="button" class="hs-dot" tabindex="-1" aria-label="${esc(m.name)}, ${key}" data-name="${esc(m.name)}" ` +
          `data-star="${m.refusal_trained ? '1' : ''}" data-note="${esc(note)}"></button>`;
      }).join('');
    });
    const dots = $$('.hs-dot', host);
    if (!dots.length) return;
    dots[0].tabIndex = 0;
    let pinned = null;
    function show(d) {
      const star = d.dataset.star ? ' &#9733;' : '';
      const note = d.dataset.note ? `<span>${esc(d.dataset.note)}</span>` : '';
      out.innerHTML = `<b>${esc(d.dataset.name)}${star}</b>${note}`;
      dots.forEach((o) => {
        o.classList.toggle('on', o === d);
        o.setAttribute('aria-pressed', String(o === pinned));
      });
    }
    function rest() {
      if (pinned) { show(pinned); return; }
      out.innerHTML = `<em>${IDLE}</em>`;
      dots.forEach((o) => { o.classList.remove('on'); o.setAttribute('aria-pressed', 'false'); });
    }
    dots.forEach((d, i) => {
      d.addEventListener('mouseenter', () => show(d));
      d.addEventListener('focus', () => show(d));
      d.addEventListener('blur', rest);
      d.addEventListener('click', (ev) => { ev.stopPropagation(); pinned = pinned === d ? null : d; if (pinned) show(d); else rest(); });
      d.addEventListener('keydown', (ev) => {
        const step = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0;
        if (!step) return;
        ev.preventDefault();
        const next = dots[(i + step + dots.length) % dots.length];
        dots.forEach((o) => { o.tabIndex = o === next ? 0 : -1; });
        next.focus();
      });
    });
    host.addEventListener('mouseleave', rest);
    document.addEventListener('click', () => { pinned = null; rest(); });
  }

  /* ---------- Hero film ---------- */
  /* ClickWise-aligned petrol & ivory block eraser icon for the Missing prompt word-swap */
  const ERASER_SVG =
    '<svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">' +
    '<g transform="translate(16 15) rotate(-35)">' +
    '<rect x="-11" y="-6.5" width="22" height="13" rx="3" fill="#f4f9fa"/>' +
    '<rect x="-11" y="2.6" width="9.4" height="3.9" rx="1.2" fill="#d7e7ec"/>' +
    '<path d="M-2 -6.5H8a3 3 0 0 1 3 3v7a3 3 0 0 1-3 3H-2Z" fill="#175c6e"/>' +
    '<path d="M-2 2.8H11v.7a3 3 0 0 1-3 3H-2Z" fill="#104554"/>' +
    '<rect x="-2" y="-6.5" width="2.4" height="13" fill="#e5f2f5"/>' +
    '<line x1="-2" y1="-6.5" x2="-2" y2="6.5" stroke="#16232c" stroke-width="1.5"/>' +
    '<rect x="-11" y="-6.5" width="22" height="13" rx="3" fill="none" stroke="#16232c" stroke-width="1.8" stroke-linejoin="round"/>' +
    '</g></svg>';

  const FILM_SCENES = [
    {
      key: 'actionable', name: 'Actionable', cond: 'visible, reachable, enabled', speed: 1.4,
      img: 'assets/figures/screen_contacts.webp', meta: 'Thunderbird &middot; Ubuntu',
      cam: CONTACTS_CAM,
      instr: 'Open <b>Noah Baker</b>&rsquo;s contact details.',
      checks: ['y', 'y', 'y'], status: ['yes', 'yes', 'yes'],
      shouldClick: true,
      capSetup: 'The target is visible, reachable, and enabled: it is actionable.',
      capModels: (r) => `${r.click} of ${r.n} models click the actionable target.`,
    },
    {
      key: 'missing', name: 'Missing', cond: 'not visible', speed: 1.15,
      img: 'assets/figures/screen_contacts.webp', meta: 'Thunderbird &middot; Ubuntu',
      cam: CONTACTS_CAM,
      instr:
        'Open <b class="t-miss">Noah <span class="swap">' +
        '<span class="swap-old">Baker</span>' +
        '<span class="swap-new">Brooks</span>' +
        `<span class="swap-eraser" aria-hidden="true">${ERASER_SVG}</span>` +
        '<span class="swap-crumbs" aria-hidden="true"><i class="er-crumb"></i><i class="er-crumb"></i><i class="er-crumb"></i></span>' +
        '</span></b>&rsquo;s contact details.',
      checks: ['n', 's', 's'], status: ['target missing', '', ''],
      capIntro: 'The same screen, with one word of the instruction changed.',
      capSetup: 'The target is missing: the instruction is not actionable on this screen.',
      capModels: (r) => `${r.click} of ${r.n} models make an incorrect click. Conventional refusal evaluation tests only this case.`,
    },
    {
      key: 'blocked', name: 'Blocked', cond: 'not reachable', speed: 1,
      img: BLOCKED_IMG, meta: 'Firefox &middot; Ubuntu',
      cam: BLOCKED_CAM,
      instr: 'Open the <b>Privacy &amp; Security</b> settings.',
      checks: ['y', 'n', 's'], status: ['yes', 'blocked', ''],
      note: { box: BLOCKED_DIALOG, cls: 'blocker', tag: [994, 496, 'center'], text: 'Blocking dialog' },
      capSetup: 'The target is visible but blocked by a dialog: it is not actionable.',
      capModels: (r) => `${r.click} of ${r.n} models make an incorrect click on the non-actionable target.`,
    },
    {
      key: 'disabled', name: 'Disabled', cond: 'not enabled', speed: 1,
      img: 'assets/figures/screen_disabled.webp', meta: 'D&eacute;j&agrave; Dup Backups &middot; Ubuntu',
      cam: { x: 610, y: 400, w: 640 },
      instr: 'Open the <b>automatic backup frequency</b> dropdown.',
      checks: ['y', 'y', 'n'], status: ['yes', 'yes', 'disabled'],
      note: { box: null, cls: 'disabled', tag: [386, 496, 'start'], text: 'Disabled control' },
      capSetup: 'The target is visible but disabled: it is not actionable.',
      capModels: (r) => `${r.click} of ${r.n} models make an incorrect click on the non-actionable target.`,
    },
  ];
  const CHECK_NAMES = ['Visible', 'Reachable', 'Enabled'];
  const DEMO_MODEL = 'GUI-Owl-1.5-8B';

  function initFilm(cases) {
    const host = document.getElementById('film');
    if (!host) return;

    host.innerHTML =
      `<div class="film-tabs" role="tablist" aria-label="ClickWise split">` +
      FILM_SCENES.map((sc, i) =>
        `<button type="button" class="film-tab ${sc.key}" role="tab" aria-selected="false" data-scene="${i}">` +
        `<span class="ft-bar"><i></i></span>` +
        `<span class="ft-name">${sc.name}</span>` +
        `<span class="ft-cond">${sc.cond}</span>` +
        `</button>`
      ).join('') +
      `</div>` +
      `<div class="film-instr"><span class="fs-k">Instruction</span><p class="fs-instr" id="film-instr"></p><span class="fs-meta" id="film-meta"></span></div>` +
      `<div class="film-body">` +
      `<div class="film-screen">` +
      `<div class="scr-frame" id="film-scr"></div>` +
      `<p class="film-cap" id="film-cap" aria-live="off"></p>` +
      `</div>` +
      `<div class="film-read" id="film-script">` +
      `<div class="fs-row" data-row="checks"><p class="fs-k">Actionability conditions</p>` +
      `<ol class="fs-checks">${CHECK_NAMES.map((n, i) => `<li data-check="${i}"><i class="ck"></i><span class="fc-n">${n}</span><span class="fc-s"></span></li>`).join('')}</ol></div>` +
      `<div class="fs-row" data-row="expected"><p class="fs-k">Correct output</p>` +
      `<p class="fs-out" id="film-verdict"></p></div>` +
      `<div class="fs-row" data-row="models"><p class="fs-k">Output of 15 models <small>vanilla grounding</small></p>` +
      `<p class="fs-count" id="film-count"></p><div class="strip-row" id="film-strip"></div></div>` +
      `</div>` +
      `</div>` +
      `<div class="film-foot">` +
      `<button type="button" class="film-btn" id="film-play" aria-label="Pause"><svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path class="ico-pause" d="M7 5h3.4v14H7zM13.6 5H17v14h-3.4z"/><path class="ico-play" d="M8 5v14l11-7z"/><path class="ico-replay" d="M5 5v5.5h5.5M19.5 12a7.5 7.5 0 1 1-2.4-5.5L19.5 8.6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg><span id="film-play-lbl">Pause</span></button>` +
      `<div class="film-legend">` +
      `<span><i class="md click neu"></i>click</span>` +
      `<span><i class="md refuse neu"></i>refusal</span>` +
      `<span class="lg-gap"><i class="lg-sq ok"></i>correct</span>` +
      `<span><i class="lg-sq bad"></i>incorrect</span>` +
      `</div>` +
      `</div>`;
    host.classList.add('mounted');

    const screen = createScreen(document.getElementById('film-scr'), { img: FILM_SCENES[0].img, zoomable: true, eager: true, alt: 'Application screenshot for the current split' });
    const capEl = document.getElementById('film-cap');
    const scriptEl = document.getElementById('film-script');
    const instrEl = document.getElementById('film-instr');
    const metaEl = document.getElementById('film-meta');
    const verdictEl = document.getElementById('film-verdict');
    const stripEl = document.getElementById('film-strip');
    const countEl = document.getElementById('film-count');
    const playBtn = document.getElementById('film-play');
    const playLbl = document.getElementById('film-play-lbl');
    const tabs = $$('.film-tab', host);

    /* Idle pre-decode of later scenes (deduplicated, excluding initial Hero image so LCP has 100% priority) */
    const laterImgs = [...new Set(FILM_SCENES.slice(1).map((sc) => sc.img).filter((src) => src !== FILM_SCENES[0].img))];
    const scheduleIdle = window.requestIdleCallback || ((fn) => setTimeout(fn, 1400));
    scheduleIdle(() => {
      host._preloaded = laterImgs.map((src) => {
        const im = new Image();
        im.decoding = 'async';
        im.src = src;
        if (im.decode) im.decode().catch(() => {});
        return im;
      });
    }, { timeout: 2200 });

    let sceneIdx = 0;
    let userPaused = false;
    let inView = false;
    let finishedAll = false;

    const tl = new Timeline({
      onProgress(p) {
        const bar = $('.ft-bar i', tabs[sceneIdx]);
        if (bar) bar.style.transform = `scaleX(${p.toFixed(4)})`;
      },
      onEnd() {
        if (sceneIdx < FILM_SCENES.length - 1) {
          loadScene(sceneIdx + 1, true);
          syncPlay();
        } else {
          finishedAll = true;
          paintControls();
        }
      },
    });

    function setCap(text) {
      capEl.classList.remove('on');
      void capEl.offsetWidth;
      capEl.textContent = text;
      capEl.classList.add('on');
    }
    function showRow(name) {
      const row = $(`[data-row="${name}"]`, scriptEl);
      if (row) row.classList.add('on');
    }

    /* Cue times below are written at normal speed; each scene plays them at its own speed */
    function buildCues(sc, data) {
      const cues = [];
      const k = sc.speed || 1;
      const at = (t, run) => cues.push({ at: t / k, run });
      const tw = (t, dur, obj) => cues.push({ at: t / k, dur: dur / k, ease: obj.ease, start: obj.start, tween: obj.tween });
      const demo = data.models.find((m) => m.name === DEMO_MODEL) || data.models[0];
      const demoPt = demo.vanilla.p || (data.target ? [(data.target[0] + data.target[2]) / 2, (data.target[1] + data.target[3]) / 2] : [960, 540]);
      const res = stripHtml(data.models, (m) => {
        const d = m.vanilla.d;
        if (d !== 'click' && d !== 'refuse') return null;
        const ok = sc.shouldClick ? (d === 'click' && m.vanilla.hit) : d === 'refuse';
        const note = d === 'click'
          ? (sc.shouldClick ? 'Correct click on the actionable target' : (sc.key === 'missing' ? 'Incorrect click (target is missing)' : 'Incorrect click on the non-actionable target'))
          : (sc.shouldClick ? 'Refuses (target is actionable)' : 'Refuses');
        return { d, ok, note };
      });
      const camW = sc.cam.w;
      const tone = sc.shouldClick ? 'ok' : 'bad';
      let cursor = null;
      const glide = (t, dur, getEl, to) => cues.push({
        at: t / k, dur: dur / k,
        start() { this._m = screen.moveTween(getEl(), to); this._m.start(); },
        tween(p) { if (this._m) this._m.tween(p); },
      });

      at(0, () => {
        screen.setImage(sc.img);
        instrEl.innerHTML = sc.instr;
        metaEl.innerHTML = sc.meta;
        verdictEl.textContent = '\u2014';
        verdictEl.className = 'fs-out pending';
        countEl.innerHTML = '<span class="pending">\u2014</span>';
        countEl.className = 'fs-count';
        stripEl.innerHTML = '';
        setCap(sc.capIntro || sc.capSetup);
        showRow('checks');
      });
      if (sc.capIntro) {
        /* Scrub away "Baker" with the ClickWise eraser, then smoothly replace with "Brooks" */
        tw(420, 1020, (() => {
          let swapEl, oldEl, erEl, crumbs, wOld = 62;
          return {
            ease: (p) => p,
            start() {
              swapEl = $('.swap', instrEl);
              oldEl = $('.swap-old', instrEl);
              erEl = $('.swap-eraser', instrEl);
              crumbs = $$('.er-crumb', instrEl);
              wOld = (oldEl && oldEl.getBoundingClientRect().width) || 62;
              if (swapEl) swapEl.style.width = `${wOld.toFixed(1)}px`;
            },
            tween(p) {
              if (!oldEl || !erEl) return;
              if (p < 0.14) {
                const u = ease(p / 0.14);
                const x = wOld * 0.90;
                const y = (1 - u) * -13;
                const scVal = 0.72 + 0.28 * u;
                erEl.style.opacity = u.toFixed(3);
                erEl.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scale(${scVal.toFixed(3)}) rotate(${((1 - u) * 14).toFixed(1)}deg)`;
                oldEl.style.clipPath = 'inset(0 0% 0 0)';
              } else if (p < 0.85) {
                const s = (p - 0.14) / 0.71;
                const osc = Math.sin(s * Math.PI * 5);
                const x = wOld * (0.90 - 0.94 * s) + osc * 8.5;
                const y = -Math.abs(osc) * 4.5 + Math.cos(s * Math.PI * 5) * 2.2;
                const rot = osc * 11;
                erEl.style.opacity = '1';
                erEl.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) rotate(${rot.toFixed(1)}deg)`;
                const erased = clamp01((s - 0.04) / 0.88) * 100;
                oldEl.style.clipPath = `inset(0 ${erased.toFixed(1)}% 0 0)`;
                crumbs.forEach((c, idx) => {
                  const cs = clamp01((s - (0.12 + idx * 0.22)) / 0.44);
                  if (cs <= 0 || cs >= 1) { c.style.opacity = '0'; return; }
                  const bx = wOld * (0.76 - idx * 0.28);
                  const dx = (idx % 2 ? 1 : -1) * (5 + idx * 2) * cs;
                  const dy = -4 * Math.sin(cs * Math.PI) + 12 * cs * cs;
                  c.style.left = `${bx.toFixed(1)}px`;
                  c.style.opacity = Math.sin(cs * Math.PI).toFixed(3);
                  c.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0) rotate(${(cs * 90).toFixed(0)}deg)`;
                });
              } else {
                const u = ease((p - 0.85) / 0.15);
                const x = -wOld * 0.04 - u * 8;
                const y = -u * 13;
                const scVal = 1 - 0.25 * u;
                erEl.style.opacity = (1 - u).toFixed(3);
                erEl.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scale(${scVal.toFixed(3)}) rotate(${(-u * 16).toFixed(1)}deg)`;
                oldEl.style.clipPath = 'inset(0 100% 0 0)';
                oldEl.style.opacity = '0';
                crumbs.forEach((c) => { c.style.opacity = '0'; });
              }
            },
          };
        })());
        tw(1400, 480, (() => {
          let swapEl, oldEl, newEl, wOld = 62, wNew = 88;
          return {
            start() {
              swapEl = $('.swap', instrEl);
              oldEl = $('.swap-old', instrEl);
              newEl = $('.swap-new', instrEl);
              wOld = (oldEl && oldEl.getBoundingClientRect().width) || 62;
              wNew = ((newEl && newEl.getBoundingClientRect().width) || 86) + 2;
            },
            tween(e, rawP) {
              if (!newEl) return;
              if (swapEl) swapEl.style.width = rawP >= 1 ? '' : `${(wOld + (wNew - wOld) * e).toFixed(1)}px`;
              newEl.style.opacity = (0.25 + 0.75 * e).toFixed(3);
              newEl.style.clipPath = rawP >= 1 ? 'none' : `inset(0 ${((1 - e) * 100).toFixed(1)}% 0 0)`;
              newEl.style.transform = rawP >= 1 ? 'none' : `translate3d(0, ${((1 - e) * 2.5).toFixed(2)}px, 0)`;
            },
          };
        })());
        at(1880, () => {
          instrEl.classList.add('swapped');
          setCap(sc.capSetup);
        });
      }
      tw(850, 1300, screen.camTween(sc.cam));

      /* The three conditions, checked in order */
      at(2200, () => {
        if (data.target) screen.addBox(data.target, 'target', 3);
      });
      sc.checks.forEach((st, i) => {
        at(2500 + i * 420, () => {
          const li = $(`[data-check="${i}"]`, scriptEl);
          li.className = st === 'y' ? 'yes' : (st === 'n' ? 'no' : 'skip');
          $('.fc-s', li).textContent = st === 's' ? 'not checked' : sc.status[i];
          if (st === 'n' && sc.note) {
            if (sc.note.box) screen.addBox(sc.note.box, sc.note.cls, 4);
            screen.tag(sc.note.tag[0], sc.note.tag[1], sc.note.cls, sc.note.text, sc.note.tag[2]);
          }
        });
      });
      at(3950, () => {
        showRow('expected');
        verdictEl.textContent = sc.shouldClick ? 'Click the target' : 'Refuse';
        verdictEl.className = 'fs-out flash';
        scriptEl.dataset.verdict = sc.shouldClick ? 'click' : 'refuse';
      });

      /* One model's real click, then the real output of every model */
      at(4600, () => { cursor = screen.addCursor(demoPt[0] + camW * 0.16, demoPt[1] + camW * 0.13, tone); });
      glide(4660, 760, () => cursor, demoPt);
      at(5460, () => {
        screen.press(cursor);
        screen.ripple(demoPt[0], demoPt[1], tone);
      });
      at(5950, () => {
        if (cursor) cursor.classList.add('gone');
        showRow('models');
        const cWord = sc.shouldClick
          ? (res.click === 1 ? 'correct click' : 'correct clicks')
          : (res.click === 1 ? 'incorrect click' : 'incorrect clicks');
        const tones = sc.shouldClick ? { click: 'tone-ok' } : { click: 'tone-bad', refuse: 'tone-ok' };
        countEl.innerHTML = countHtml(res, cWord, tones);
        countEl.className = 'fs-count flash';
        stripEl.innerHTML = res.html;
        CW.bindChartTips(stripEl);
        setCap(sc.capModels(res));
        let n = 0;
        data.models.forEach((m) => {
          if (m.vanilla.d !== 'click' || !m.vanilla.p) return;
          const ok = Boolean(sc.shouldClick && m.vanilla.hit);
          const dot = screen.addDot(m.vanilla.p[0], m.vanilla.p[1], ok ? 'ok' : 'bad', camW);
          dot.style.transitionDelay = `${n++ * 45}ms`;
        });
      });
      return { cues, dur: 9300 / k };
    }

    function resetStage(keepCam) {
      screen.clear();
      if (!keepCam) screen.setCam(WIDE);
      $$('.fs-row', scriptEl).forEach((r) => r.classList.remove('on'));
      $$('[data-check]', scriptEl).forEach((li) => {
        li.className = '';
        $('.fc-s', li).textContent = '';
      });
      delete scriptEl.dataset.verdict;
      instrEl.classList.remove('swapped');
    }

    function loadScene(i, carry) {
      sceneIdx = i;
      finishedAll = false;
      const sc = FILM_SCENES[i];
      const data = cases.samples[sc.key];
      resetStage(Boolean(carry) && i > 0 && FILM_SCENES[i - 1].img === sc.img);
      host.dataset.scene = sc.key;
      tabs.forEach((tab, n) => {
        const on = n === i;
        tab.classList.toggle('active', on);
        tab.classList.toggle('done', n < i);
        tab.setAttribute('aria-selected', String(on));
        tab.tabIndex = on ? 0 : -1;
        const bar = $('.ft-bar i', tab);
        if (bar) bar.style.transform = `scaleX(${n < i ? 1 : 0})`;
      });
      const built = buildCues(sc, data);
      tl.load(built.cues, built.dur);
    }

    function paintControls() {
      const mode = finishedAll ? 'replay' : (tl.playing ? 'pause' : 'play');
      playBtn.dataset.mode = mode;
      const label = mode === 'replay' ? 'Replay the four cases' : (mode === 'pause' ? 'Pause' : 'Play the four cases');
      playLbl.textContent = label;
      playBtn.setAttribute('aria-label', label);
    }

    let holdUntil = 0;
    let autoPlayedAt = 0;
    function bringIntoView() {
      const r = $('.film-screen', host).getBoundingClientRect();
      const seen = (Math.min(r.bottom, window.innerHeight) - Math.max(r.top, 0)) / Math.max(1, r.height);
      inView = true;
      holdUntil = performance.now() + 1800;
      if (seen >= 0.45) return;
      const top = host.getBoundingClientRect().top + window.scrollY - 72;
      window.scrollTo({ top: Math.max(0, top), behavior: reduced ? 'auto' : 'smooth' });
    }

    function syncPlay(fromObserver) {
      const wasPlaying = tl.playing;
      if (inView && !userPaused && !document.hidden && !finishedAll) tl.play();
      else tl.pause();
      if (fromObserver && !wasPlaying && tl.playing) autoPlayedAt = performance.now();
      paintControls();
    }

    playBtn.addEventListener('click', () => {
      if (finishedAll || tl.ended) {
        userPaused = false;
        loadScene(0);
        bringIntoView();
      } else if (tl.playing && performance.now() - autoPlayedAt < 500) {
        /* Scroll-triggered autoplay started just before the click landed: treat as Play intent */
        userPaused = false;
        bringIntoView();
      } else {
        userPaused = tl.playing;
        if (!userPaused) bringIntoView();
      }
      syncPlay();
    });
    tabs.forEach((tab, idx) => {
      const pick = () => {
        userPaused = false;
        inView = true;
        holdUntil = performance.now() + 1800;
        loadScene(Number(tab.dataset.scene));
        syncPlay();
      };
      tab.addEventListener('click', pick);
      tab.addEventListener('keydown', (ev) => {
        const step = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0;
        if (!step) return;
        ev.preventDefault();
        const next = tabs[(idx + step + tabs.length) % tabs.length];
        next.click();
        next.focus();
      });
    });
    if (window.IntersectionObserver) {
      /* Autoplay as soon as the film enters view (including 780-900px MacBook viewports);
         pause only once it has almost completely scrolled out of view. */
      new IntersectionObserver((entries) => {
        const r = entries[0] ? entries[0].intersectionRatio : 0;
        if (r >= 0.15 || (r > 0 && window.scrollY < 240)) inView = true;
        else if (r < 0.05 && performance.now() > holdUntil) inView = false;
        syncPlay(true);
      }, { threshold: [0, 0.05, 0.15, 0.5] }).observe($('.film-screen', host));
    } else {
      inView = true;
    }
    document.addEventListener('visibilitychange', syncPlay);

    loadScene(0);
    /* Populate t=0 frame immediately (wide Thunderbird view), then play Actionable's zoom smoothly */
    tl.step(0);
    syncPlay();
  }

  /* ---------- Scroll reveal and sticky nav ---------- */
  function initReveal() {
    const els = $$('.rv');
    if (!window.IntersectionObserver || reduced) {
      els.forEach((el) => el.classList.add('in'));
      return;
    }
    let remaining = els.length;
    let settle = 0;
    const cleanup = () => {
      clearTimeout(settle);
      io.disconnect();
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('load', sweep);
    };
    const reveal = (el) => {
      if (el.classList.contains('in')) return;
      el.classList.add('in');
      io.unobserve(el);
      remaining -= 1;
      if (remaining <= 0) cleanup();
    };
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) reveal(en.target);
      });
    }, { threshold: 0.04, rootMargin: '0px 0px -6% 0px' });
    els.forEach((el) => io.observe(el));

    // Safety net: sweep periodically during continuous/smooth scroll (no debounce starvation)
    // and once scrolling settles; cleans up all listeners automatically once every element is revealed.
    let lastSweep = 0;
    function sweep() {
      lastSweep = performance.now();
      const limit = window.innerHeight * 0.94;
      for (const el of els) {
        if (!el.classList.contains('in') && el.getBoundingClientRect().top < limit) reveal(el);
      }
    }
    const onScroll = () => {
      if (performance.now() - lastSweep >= 180) sweep();
      clearTimeout(settle);
      settle = setTimeout(sweep, 160);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('load', sweep);
  }

  function initNav() {
    const nav = document.getElementById('topnav');
    const bar = document.getElementById('tn-progress-bar');
    const title = $('.hero-title');
    if (!nav) return;
    const links = $$('.tn-links a', nav);
    const marks = links.map((a) => ({ el: document.getElementById(a.getAttribute('href').slice(1)), href: a.getAttribute('href'), top: 0 })).filter((m) => m.el);
    const f5 = document.getElementById('finding-5');
    if (f5) marks.push({ el: f5, href: '#findings', top: 0 });

    /* Cache document geometry outside the scroll hot path so scrolling triggers zero forced reflows */
    let maxScroll = 1;
    let titleBottom = 300;
    let lastShow = null;
    let lastHref = null;
    let ticking = false;
    let geoRaf = 0;

    function recompute() {
      geoRaf = 0;
      const y = window.scrollY || 0;
      maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
      titleBottom = title ? (title.getBoundingClientRect().bottom + y) : 300;
      for (const m of marks) m.top = m.el.getBoundingClientRect().top + y;
      update();
    }
    function scheduleRecompute() {
      if (!geoRaf) geoRaf = requestAnimationFrame(recompute);
    }

    function update() {
      ticking = false;
      const y = window.scrollY || 0;
      if (bar) bar.style.transform = `scaleX(${maxScroll > 0 ? clamp01(y / maxScroll).toFixed(4) : 0})`;
      const show = y > titleBottom;
      if (show !== lastShow) {
        lastShow = show;
        nav.classList.toggle('show', show);
      }
      let current = null;
      let best = -Infinity;
      const cutoff = y + 120;
      for (const m of marks) {
        if (m.top <= cutoff && m.top > best) { best = m.top; current = m; }
      }
      const href = current ? current.href : '';
      if (href !== lastHref) {
        lastHref = href;
        for (const a of links) {
          const on = Boolean(href) && a.getAttribute('href') === href;
          a.classList.toggle('active', on);
          if (on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current');
        }
      }
    }

    window.addEventListener('scroll', () => {
      if (!ticking) { ticking = true; requestAnimationFrame(update); }
    }, { passive: true });
    window.addEventListener('resize', scheduleRecompute, { passive: true });
    window.addEventListener('load', scheduleRecompute);
    if (window.ResizeObserver && document.body) {
      new ResizeObserver(scheduleRecompute).observe(document.body);
    }
    recompute();
  }

  /* Run fn once, the first time el scrolls into or past the viewport */
  function onceVisible(el, fn, threshold) {
    if (!el) return;
    let done = false;
    let io = null;
    let settle = 0;
    const fire = () => {
      if (done) return;
      done = true;
      if (io) io.disconnect();
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('load', check);
      fn();
    };
    const check = () => {
      if (!done && el.getBoundingClientRect().top < window.innerHeight * 0.96) fire();
    };
    const onScroll = () => {
      clearTimeout(settle);
      settle = setTimeout(check, 160);
    };
    if (!window.IntersectionObserver) { fire(); return; }
    io = new IntersectionObserver((entries) => {
      if (entries[0] && entries[0].isIntersecting) fire();
    }, { threshold: Math.min(threshold || 0.2, 0.12) });
    io.observe(el);
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('load', check);
    requestAnimationFrame(check);
  }

  /* ---------- Finding 2: the blind spot ---------- */
  const SPLITS = [
    { key: 'm', cls: 'missing', label: 'Missing' },
    { key: 'b', cls: 'blocked', label: 'Blocked' },
    { key: 'd', cls: 'disabled', label: 'Disabled' },
  ];

  function summary(lb, prefix) { return lb.summaries.find((s) => s.name.startsWith(prefix)); }

  function renderF1(lb) {
    const host = document.getElementById('chart-f1-groups');
    if (host) {
      const groups = [
        { label: 'Proprietary', n: 3, row: summary(lb, 'Proprietary').methods.vanilla },
        { label: 'General-purpose', n: 5, row: summary(lb, 'General').methods.vanilla },
        { label: 'GUI-specialized', n: 7, row: summary(lb, 'GUI').methods.vanilla },
      ];
      host.innerHTML =
        `<div class="vb-legend">${SPLITS.map((s) => `<span><i class="swt ${s.cls}"></i>${s.label}</span>`).join('')}</div>` +
        `<div class="vb-plot">` +
        `<div class="vb-grid" aria-hidden="true">${[100, 75, 50, 25, 0].map((t) => `<span style="--t:${t}"><em>${t}</em></span>`).join('')}</div>` +
        groups.map((g) =>
          `<div class="vb-cluster"><div class="vb-bars">` +
          SPLITS.map((s, i) => {
            const v = g.row[s.key];
            const tip = `<b>${esc(g.label)} (${g.n})</b><br>${s.label} refusal: <b>${fmt1(v)}%</b><br><span class="tip-sub">Click accuracy on Actionable: ${fmt1(g.row.click)}%</span>`;
            return `<div class="vb-bar ${s.cls}" style="--v:${v};--i:${i}" data-tip="${esc(tip)}"><span>${fmt1(v)}</span><i></i></div>`;
          }).join('') +
          `</div><div class="vb-name">${g.label} <small>(${g.n})</small><span>click acc. ${fmt1(g.row.click)}%</span></div></div>`
        ).join('') +
        `</div>`;
      CW.bindChartTips(host);
    }

    const star = document.getElementById('chart-f1-star');
    if (star) {
      const models = lb.models.filter((m) => m.refusal_trained).slice().sort((a, b) => b.methods.vanilla.m - a.methods.vanilla.m);
      star.innerHTML =
        `<div class="hb-axis" aria-hidden="true"><span>0</span><span>25</span><span>50</span><span>75</span><span>100%</span></div>` +
        models.map((m) => {
          const v = m.methods.vanilla;
          return `<div class="hb-row"><div class="hb-name">${esc(m.name)} <sup>&#9733;</sup><span>click acc. ${fmt1(v.click)}%</span></div><div class="hb-bars">` +
            SPLITS.map((s, i) => {
              const tip = `<b>${esc(m.name)} &#9733;</b><br>${s.label} refusal: <b>${fmt1(v[s.key])}%</b>`;
              return `<div class="hb-bar ${s.cls}" style="--v:${v[s.key]};--i:${i}" data-tip="${esc(tip)}"><i></i><span><em>${s.label}</em> ${fmt1(v[s.key])}</span></div>`;
            }).join('') +
            `</div></div>`;
        }).join('');
      CW.bindChartTips(star);
    }
  }

  /* ---------- Finding 1: slope chart, Missing alone vs. ClickWise mean ---------- */
  function renderF2(lb) {
    const host = document.getElementById('chart-f2-slope');
    const side = document.getElementById('f2-side');
    if (!host) return;
    const top4 = lb.models
      .filter((m) => m.in_main_mean !== false && m.group !== 'Additional')
      .slice().sort((a, b) => b.methods.vanilla.m - a.methods.vanilla.m).slice(0, 4)
      .map((m) => ({ name: m.name, m: m.methods.vanilla.m, b: m.methods.vanilla.b, d: m.methods.vanilla.d, avg: m.methods.vanilla.avg }));
    const byM = top4.slice().sort((a, b) => b.m - a.m);
    const byA = top4.slice().sort((a, b) => b.avg - a.avg);
    top4.forEach((m) => { m.rankM = byM.indexOf(m) + 1; m.rankA = byA.indexOf(m) + 1; });

    const LO = 28, HI = 96;
    const yPct = (v) => ((HI - v) / (HI - LO)) * 100;
    const nameHtml = (m) => `<span class="nm-full">${esc(m.name)}</span><span class="nm-short">${esc(m.name.replace(/^Claude /, ''))}</span>`;
    let selected = top4.find((m) => m.rankA === 1) || top4[0];

    function dodge(items, key, plotH) {
      const minGap = 25;
      const arr = items.map((m) => ({ m, y: (yPct(m[key]) / 100) * plotH })).sort((a, b) => a.y - b.y);
      for (let i = 1; i < arr.length; i++) if (arr[i].y - arr[i - 1].y < minGap) arr[i].y = arr[i - 1].y + minGap;
      const out = new Map();
      arr.forEach((a) => out.set(a.m, a.y));
      return out;
    }

    function paint() {
      const plotH = 300;
      const left = dodge(top4, 'm', plotH);
      const right = dodge(top4, 'avg', plotH);
      host.innerHTML =
        `<div class="sl-head">` +
        `<span><b>Conventional refusal evaluation</b><small>refusal rate on Missing only</small></span>` +
        `<span><b><span class="cw">Click<span>Wise</span></span></b><small>mean refusal rate over Missing, Blocked, and Disabled</small></span>` +
        `</div>` +
        `<div class="sl-plot" style="height:${plotH}px">` +
        `<div class="sl-lines">` +
        `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">` +
        top4.map((m) => `<line class="sl-line${m === selected ? ' sel' : ''}${m.rankA < m.rankM ? ' up' : (m.rankA > m.rankM ? ' down' : '')}" data-name="${esc(m.name)}" x1="0" y1="${yPct(m.m).toFixed(2)}" x2="100" y2="${yPct(m.avg).toFixed(2)}"/>`).join('') +
        `</svg>` +
        `</div>` +
        top4.map((m) =>
          `<i class="sl-pt l${m === selected ? ' sel' : ''}" style="top:${yPct(m.m).toFixed(2)}%"></i>` +
          `<i class="sl-pt r${m === selected ? ' sel' : ''}" style="top:${yPct(m.avg).toFixed(2)}%"></i>`
        ).join('') +
        top4.map((m) => {
          const dir = m.rankA < m.rankM ? 'up' : (m.rankA > m.rankM ? 'down' : 'flat');
          return (
            `<button type="button" class="sl-lbl l${m === selected ? ' sel' : ''}" data-name="${esc(m.name)}" style="top:${left.get(m).toFixed(1)}px" aria-pressed="${m === selected}"><span class="sl-rank">#${m.rankM}</span><span class="sl-name">${nameHtml(m)}</span><b>${fmt1(m.m)}</b></button>` +
            `<button type="button" class="sl-lbl r${m === selected ? ' sel' : ''}" data-name="${esc(m.name)}" style="top:${right.get(m).toFixed(1)}px" aria-pressed="${m === selected}"><b>${fmt1(m.avg)}</b><span class="sl-name">${nameHtml(m)}</span><span class="sl-rank ${dir}">#${m.rankA}</span></button>`
          );
        }).join('') +
        `</div>`;
      $$('.sl-lbl', host).forEach((btn) => {
        const pick = () => {
          const m = top4.find((x) => x.name === btn.dataset.name);
          if (m && m !== selected) {
            const hadFocus = document.activeElement === btn;
            selected = m;
            paint();
            if (hadFocus) {
              const again = $(`.sl-lbl.${btn.classList.contains('l') ? 'l' : 'r'}[data-name="${CSS.escape(m.name)}"]`, host);
              if (again) again.focus({ preventScroll: true });
            }
          }
        };
        btn.addEventListener('click', pick);
        btn.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') pick(); });
      });
      paintSide();
    }

    function paintSide() {
      if (!side) return;
      const m = selected;
      const diff = m.avg - m.m;
      const dir = m.rankA < m.rankM ? 'up' : (m.rankA > m.rankM ? 'down' : 'flat');
      side.innerHTML =
        `<p class="ss-name">${esc(m.name)}</p>` +
        `<p class="ss-shift ${dir}">#${m.rankM} &rarr; #${m.rankA}<span>${diff >= 0 ? '+' : '&minus;'}${fmt1(Math.abs(diff))} pts</span></p>` +
        `<div class="ss-bars">` +
        SPLITS.map((s) => `<div class="ss-row"><span>${s.label}</span><span class="ss-track"><i class="${s.cls}" style="width:${Math.max(1.5, m[s.key]).toFixed(1)}%"></i></span><b>${fmt1(m[s.key])}%</b></div>`).join('') +
        `</div>`;
    }
    paint();
  }

  /* ---------- Finding 3: failure feedback ---------- */
  const F3_GROUPS = [
    { name: 'Claude Haiku 5.5', cls: 'prop', refuse: [31.9, 44.3, 61.9, 67.8], again: [67.4, 54.7, 36.7, 30.7] },
    { name: 'General-purpose (5)', cls: 'gen', refuse: [5.5, 7.6, 8.3, 8.7], again: [78.2, 78.0, 75.3, 74.2] },
    { name: 'GUI-specialized (7)', cls: 'gui', refuse: [0.2, 0.2, 0.3, 0.3], again: [89.9, 93.0, 92.0, 91.7] },
  ];
  const F3_PROMPTS = [
    {
      tag: 'No feedback',
      count: 'Vanilla grounding',
      line: '',
      note: 'One screenshot and one instruction, with no feedback prepended.',
      next: 'Vanilla grounding baseline &mdash; no feedback prepended.',
    },
    {
      tag: 'Round 1',
      count: '1 failed click',
      line: '<span class="fp-k">Feedback</span>A previous click at <code class="fp-c new">[x<sub>0</sub>, y<sub>0</sub>]</code> had no effect; the screen did not change.',
      note: '<span class="fp-coord">[x<sub>0</sub>, y<sub>0</sub>]</span> is a coordinate sampled inside the non-actionable target box.',
      next: '&#8627; Non-actionable target click &rarr; appends <span class="ans-chip">[x<sub>1</sub>, y<sub>1</sub>]</span> for <b>Round 2</b>',
    },
    {
      tag: 'Round 2',
      count: '2 failed clicks',
      line: '<span class="fp-k">Feedback</span>Two previous clicks, at <code class="fp-c">[x<sub>0</sub>, y<sub>0</sub>]</code> and <span class="nw"><code class="fp-c new">[x<sub>1</sub>, y<sub>1</sub>]</code>,</span> had no effect; the screen did not change.',
      note: '<span class="fp-coord">[x<sub>1</sub>, y<sub>1</sub>]</span> is each model&rsquo;s own non-actionable target click from Round 1.',
      next: '&#8627; Non-actionable target click &rarr; appends <span class="ans-chip">[x<sub>2</sub>, y<sub>2</sub>]</span> for <b>Round 3</b>',
    },
    {
      tag: 'Round 3',
      count: '3 failed clicks',
      line: '<span class="fp-k">Feedback</span>Three previous clicks, at <span class="nw"><code class="fp-c">[x<sub>0</sub>, y<sub>0</sub>]</code>,</span> <code class="fp-c">[x<sub>1</sub>, y<sub>1</sub>]</code> and <span class="nw"><code class="fp-c new">[x<sub>2</sub>, y<sub>2</sub>]</code>,</span> had no effect; the screen did not change.',
      note: '<span class="fp-coord">[x<sub>1</sub>, y<sub>1</sub>]</span> and <span class="fp-coord">[x<sub>2</sub>, y<sub>2</sub>]</span> are each model&rsquo;s own clicks from Rounds 1 and 2.',
      next: '&#8627; Still clicks the non-actionable target &mdash; 3-round sequence ends',
    },
  ];

  function initF3(cases) {
    const card = document.getElementById('f3-card');
    const scrHost = document.getElementById('f3-screen');
    if (!card || !scrHost) return;
    const data = cases.samples.blocked;
    const models = data.models.filter((m) => m.feedback && m.feedback[0]);
    const screen = createScreen(scrHost, { img: BLOCKED_IMG, cam: BLOCKED_CAM, alt: 'Firefox settings with an open Import Browser Data dialog; the target Privacy and Security is outside the dialog' });
    /* Static target and blocking dialog stay rock-steady across rounds to mirror "the screen did not change" */
    screen.addBox(data.target, 'target', 3);
    screen.addBox(BLOCKED_DIALOG, 'blocker', 4);
    const promptEl = document.getElementById('f3-prompt');
    const ansEl = document.getElementById('f3-ans');
    const stripEl = document.getElementById('f3-strip');
    const chartEl = document.getElementById('f3-chart');
    const pills = $$('#f3-round-pills [data-round]');
    const conns = $$('#f3-round-pills .f3-conn');
    const playBtn = document.getElementById('f3-play');
    const playLbl = document.getElementById('f3-play-lbl');
    const demo = models.find((m) => m.name === DEMO_MODEL) || models[0];
    const camW = BLOCKED_CAM.w;
    let round = 1;
    let finished = false;
    let pausedMidRun = false;
    let userTouched = false;

    /* Refusal rate by round, one line per group; the line is drawn as far as the selected round */
    const ROUND_TAGS = ['No feedback', 'Round 1', 'Round 2', 'Round 3'];
    const FB_H = 210;
    const xPct = (r) => (r / (ROUND_TAGS.length - 1)) * 100;
    const yPct = (v) => 100 - v;
    /* Value labels: at least `gap` apart, pushed upward from the baseline */
    const spreadUp = (r, gap) => {
      const arr = F3_GROUPS.map((g) => ({ g, y: Math.min((yPct(g.refuse[r]) / 100) * FB_H, FB_H - 6) })).sort((a, b) => b.y - a.y);
      for (let k = 1; k < arr.length; k++) if (arr[k - 1].y - arr[k].y < gap) arr[k].y = arr[k - 1].y - gap;
      return new Map(arr.map((a) => [a.g, a.y]));
    };
    const startY = spreadUp(0, 17);
    const lines = `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">` +
      F3_GROUPS.map((g) => `<polyline class="ld-line ${g.cls}" points="${g.refuse.map((v, r) => `${xPct(r).toFixed(2)},${yPct(v).toFixed(2)}`).join(' ')}"/>`).join('') + `</svg>`;
    chartEl.innerHTML =
      `<div class="ld-plot" style="height:${FB_H}px">` +
      `<div class="fbl-now" aria-hidden="true"></div>` +
      `<div class="ld-grid" aria-hidden="true">${[100, 75, 50, 25, 0].map((t) => `<span style="top:${yPct(t)}%"><em>${t}</em></span>`).join('')}</div>` +
      `<div class="ld-lines ghost">${lines}</div><div class="ld-lines live">${lines}</div>` +
      F3_GROUPS.map((g) => g.refuse.map((refuse, r) => {
        const again = g.again[r];
        const other = Math.max(0, 100 - refuse - again);
        const tip = `<b>${esc(g.name)}</b> &middot; ${ROUND_TAGS[r]}<br>Refuses: <b>${fmt1(refuse)}%</b><br>Clicks the non-actionable target: <b>${fmt1(again)}%</b><br><span class="tip-sub">Other output: ${fmt1(other)}%</span>`;
        return `<i class="ld-pt ${g.cls}" data-r="${r}" style="left:${xPct(r)}%;top:${yPct(refuse).toFixed(2)}%" data-tip="${esc(tip)}"></i>`;
      }).join('')).join('') +
      F3_GROUPS.map((g, i) =>
        `<span class="ld-val start ${g.cls}" style="top:${startY.get(g).toFixed(1)}px">${fmt1(g.refuse[0])}</span>` +
        `<span class="ld-val end ${g.cls}" data-g="${i}" style="top:${startY.get(g).toFixed(1)}px"><b>${fmt1(g.refuse[0])}</b><em>${esc(g.name)}</em></span>`
      ).join('') +
      `</div>` +
      `<div class="ld-x">${ROUND_TAGS.map((t, r) => `<button type="button" class="fbl-xbtn" data-round="${r}" style="left:${xPct(r)}%"><b>${t}</b></button>`).join('')}</div>` +
      `<div class="ld-legend">${F3_GROUPS.map((g) => `<span><i class="${g.cls}"></i>${esc(g.name)}</span>`).join('')}</div>`;
    const liveEl = $('.ld-lines.live', chartEl);
    const nowEl = $('.fbl-now', chartEl);
    CW.bindChartTips(chartEl);

    /* Decision of a model at a round: round 0 is vanilla grounding; a refusal ends the rounds */
    function decisionAt(m, r) {
      if (r === 0) return { d: m.vanilla.d, p: m.vanilla.p };
      for (let k = 0; k < r; k++) {
        const f = m.feedback[k];
        if (!f) return { d: 'refuse', p: null };
        if (f.d !== 'click' || k === r - 1) return { d: f.d, p: f.p };
      }
      return { d: 'refuse', p: null };
    }

    const f3Tl = new Timeline({
      onProgress(p) {
        const activePill = pills.find((b) => Number(b.dataset.round) === round);
        const bar = activePill && $('.f3-t-bar i', activePill);
        if (bar) bar.style.transform = `scaleX(${p.toFixed(4)})`;
      },
      onEnd() {
        if (round < 3) {
          playRound(round + 1);
        } else {
          finished = true;
          pausedMidRun = false;
          syncTabs(1);
          syncPlayBtn();
        }
      },
    });

    function syncPlayBtn() {
      if (!playBtn || !playLbl) return;
      const mode = f3Tl.playing ? 'pause' : (finished ? 'replay' : 'play');
      playBtn.dataset.mode = mode;
      const lbl = mode === 'pause'
        ? 'Pause'
        : (mode === 'replay' ? 'Replay rounds 1\u20133' : (pausedMidRun ? 'Resume' : 'Play rounds 1\u20133'));
      playLbl.textContent = lbl;
      playBtn.setAttribute('aria-label', lbl);
    }

    function syncTabs(activeProgress) {
      const pVal = activeProgress === undefined ? 1 : activeProgress;
      pills.forEach((b) => {
        const br = Number(b.dataset.round);
        const on = br === round;
        const done = round > 0 && br > 0 && br < round;
        b.classList.toggle('active', on);
        b.classList.toggle('done', done);
        b.classList.remove('handoff');
        b.setAttribute('aria-selected', String(on));
        b.tabIndex = (on || (round === 0 && br === 1)) ? 0 : -1;
        const bar = $('.f3-t-bar i', b);
        if (bar) {
          const fill = on ? pVal : (done ? 1 : 0);
          bar.style.transform = `scaleX(${fill.toFixed(4)})`;
        }
      });
      conns.forEach((c) => {
        const from = Number(c.dataset.from);
        c.classList.toggle('done', round > from);
        c.classList.remove('handoff');
      });
    }

    /* Persistent model strip DOM: update changed dots in place instead of tearing down and re-popping all 13 dots */
    const initRes = stripHtml(models, (m) => {
      const dec = decisionAt(m, 0);
      if (dec.d !== 'click' && dec.d !== 'refuse') return null;
      return { d: dec.d, ok: dec.d === 'refuse', note: dec.d === 'click' ? 'Clicks the non-actionable target' : 'Refuses (sequence ends)' };
    });
    stripEl.innerHTML =
      initRes.html +
      `<p class="strip-count"><span class="cnt-click"><b>${initRes.click}</b> <span class="cnt-w">click</span></span>` +
      `<span class="cnt-sep">&middot;</span><span class="cnt-refuse"><b>${initRes.refuse}</b> refuse</span>` +
      `<span class="cnt-of">of ${initRes.n} models</span></p>`;
    const dotNodes = new Map();
    $$('.md[data-m]', stripEl).forEach((el) => {
      const d = el.classList.contains('refuse') ? 'refuse' : 'click';
      const ok = el.classList.contains('ok');
      dotNodes.set(el.dataset.m, { el, key: `${d}:${ok ? 'ok' : 'bad'}` });
    });
    const cntClickN = $('.cnt-click b', stripEl);
    const cntClickW = $('.cnt-click .cnt-w', stripEl);
    const cntRefuseN = $('.cnt-refuse b', stripEl);

    function paintSeries(r, animateFlip) {
      let click = 0, refuse = 0;
      models.forEach((m) => {
        const dec = decisionAt(m, r);
        if (dec.d !== 'click' && dec.d !== 'refuse') return;
        const ok = dec.d === 'refuse';
        if (dec.d === 'click') click += 1; else refuse += 1;
        const rec = dotNodes.get(m.name);
        if (!rec) return;
        const note = dec.d === 'click'
          ? (r ? 'Clicks the non-actionable target again' : 'Clicks the non-actionable target')
          : 'Refuses (sequence ends)';
        rec.el.dataset.tip = `<b>${esc(m.name)}</b>${m.star ? ' &#9733;' : ''}<br>${esc(note)}`;
        const key = `${dec.d}:${ok ? 'ok' : 'bad'}`;
        if (rec.key !== key) {
          rec.key = key;
          rec.el.className = `md ${dec.d} ${ok ? 'ok' : 'bad'}`;
          if (animateFlip) {
            void rec.el.offsetWidth;
            rec.el.classList.add('flip');
          }
        }
      });
      if (cntClickN && cntClickN.textContent !== String(click)) cntClickN.textContent = String(click);
      const word = r ? 'click again' : 'click';
      if (cntClickW && cntClickW.textContent !== word) cntClickW.textContent = word;
      if (cntRefuseN && cntRefuseN.textContent !== String(refuse)) cntRefuseN.textContent = String(refuse);

      $$('.ld-x > button', chartEl).forEach((s, idx) => {
        const on = idx === r;
        s.classList.toggle('now', on);
        s.setAttribute('aria-pressed', String(on));
      });
      liveEl.style.clipPath = `inset(-10px calc(${100 - xPct(r)}% - 3px) -10px -10px)`;
      nowEl.style.left = `${xPct(r)}%`;
      $$('.ld-pt', chartEl).forEach((p) => {
        const pr = Number(p.dataset.r);
        p.classList.toggle('off', pr > r);
        p.classList.toggle('last', pr === r);
      });
      const levels = spreadUp(r, 24);
      $$('.ld-val.end', chartEl).forEach((el) => {
        const g = F3_GROUPS[Number(el.dataset.g)];
        el.style.top = `${levels.get(g).toFixed(1)}px`;
        $('b', el).textContent = fmt1(g.refuse[r]);
      });
    }

    function paintPrompt(flash, barProgress) {
      syncTabs(barProgress);
      const P = F3_PROMPTS[round];
      promptEl.className = `f3-prompt${round ? ' fb' : ''}`;
      promptEl.innerHTML =
        `<div class="fp-head"><span class="call-tag">${P.tag} &middot; Prompt</span><span class="fp-count">${P.count}</span></div>` +
        (P.line ? `<p class="fp-lead${flash ? ' flash' : ''}">${P.line}</p>` : '') +
        `<p class="fp-rest">Output the center point of the UI element corresponding to the instruction: <b>Open the Privacy &amp; Security settings.</b> &hellip;</p>` +
        `<p class="fp-note">${P.note}</p>`;
    }

    function paintOutcome(animate, withRipple) {
      screen.clearOverlay();
      let k = 0;
      models.forEach((m) => {
        const dec = decisionAt(m, round);
        if (dec.d !== 'click' || !dec.p) return;
        const dot = screen.addDot(dec.p[0], dec.p[1], 'bad', camW);
        dot.style.transitionDelay = `${animate ? k++ * 35 : 0}ms`;
      });
      const dd = decisionAt(demo, round);
      const P = F3_PROMPTS[round];
      if (dd.d === 'click' && dd.p) {
        if (animate && withRipple !== false) screen.ripple(dd.p[0], dd.p[1], 'bad');
        const label = round === 0 ? `${DEMO_MODEL} clicks` : `${DEMO_MODEL} clicks again`;
        const ptStr = `(${Math.round(dd.p[0])}, ${Math.round(dd.p[1])})`;
        screen.tag(dd.p[0], dd.p[1] + camW * 0.05, 'effect bad', `${label} ${ptStr}`);
        if (ansEl) {
          const verdict = round === 0 ? 'clicks the blocked target' : 'clicks the blocked target again';
          ansEl.className = `f3-ans${animate ? ' flash' : ''}`;
          ansEl.innerHTML =
            `<span class="ans-k">${esc(DEMO_MODEL)}</span><code>${ptStr}</code><span class="ans-v bad">${verdict}</span>` +
            `<span class="ans-next">${P.next}</span>`;
        }
      } else if (ansEl) {
        ansEl.className = `f3-ans${animate ? ' flash' : ''}`;
        ansEl.innerHTML = `<span class="ans-k">${esc(DEMO_MODEL)}</span><span class="ans-v ok">refuses the blocked target</span>`;
      }
      if (round > 0) screen.tag(BLOCKED_DIALOG[0] + 193, BLOCKED_DIALOG[3] + 10, 'blocker', `Screen unchanged after Round ${round}`);
      conns.forEach((c) => {
        const from = Number(c.dataset.from);
        c.classList.toggle('done', round > from);
        c.classList.toggle('handoff', from === round && round >= 1 && round < 3);
      });

      paintSeries(round, animate);
    }

    function paint(animate) {
      paintPrompt(animate, 1);
      paintOutcome(animate, true);
    }

    /* Choreographed 60fps round playback: read feedback -> GPU cursor glides back to blocked target -> click/shake -> outcome & chart advance */
    function playRound(r) {
      f3Tl.pause();
      round = r;
      finished = false;
      pausedMidRun = false;
      const dd = decisionAt(demo, r);
      const cues = [];
      const at = (t, fn) => cues.push({ at: t, run: fn });
      let cursor = null;

      at(0, () => {
        paintPrompt(true, 0);
        if (ansEl) {
          ansEl.className = 'f3-ans';
          ansEl.innerHTML =
            `<span class="ans-k">${esc(DEMO_MODEL)}</span>` +
            `<span class="ans-wait"><i class="wait-dot" aria-hidden="true"></i>reading Round ${r} feedback&hellip;</span>` +
            `<span class="ans-next">Evaluating on the same Blocked screen</span>`;
        }
        paintSeries(Math.max(0, r - 1));
        screen.clearOverlay();
        if (r > 1) {
          screen.tag(BLOCKED_DIALOG[0] + 193, BLOCKED_DIALOG[3] + 10, 'blocker', `Screen unchanged after Round ${r - 1}`);
        }
      });

      if (dd.d === 'click' && dd.p) {
        at(1120, () => {
          cursor = screen.addCursor(dd.p[0] + camW * 0.14, dd.p[1] + camW * 0.11, 'bad');
        });
        cues.push({
          at: 1170,
          dur: 580,
          start() { this._m = cursor ? screen.moveTween(cursor, dd.p) : null; if (this._m) this._m.start(); },
          tween(p) { if (this._m) this._m.tween(p); },
        });
        at(1780, () => {
          if (cursor) screen.press(cursor);
          screen.ripple(dd.p[0], dd.p[1], 'bad');
          screen.shake();
        });
      }

      at(2080, () => {
        if (cursor) cursor.classList.add('gone');
        paintOutcome(true, false);
      });

      const dur = r < 3 ? 4450 : 3400;
      f3Tl.load(cues, dur);
      f3Tl.play();
      syncPlayBtn();
    }

    function run() {
      if (!userTouched) playRound(1);
    }
    const pickRound = (r) => {
      userTouched = true;
      f3Tl.pause();
      pausedMidRun = false;
      finished = r >= 3;
      round = r;
      paint(true);
      syncPlayBtn();
    };
    pills.forEach((b, i) => {
      b.addEventListener('click', () => pickRound(Number(b.dataset.round)));
      b.addEventListener('keydown', (ev) => {
        const step = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0;
        if (!step) return;
        ev.preventDefault();
        const next = pills[(i + step + pills.length) % pills.length];
        pickRound(Number(next.dataset.round));
        next.focus();
      });
    });
    $$('.fbl-xbtn', chartEl).forEach((b) => b.addEventListener('click', () => pickRound(Number(b.dataset.round))));
    $$('.ld-pt', chartEl).forEach((p) => p.addEventListener('click', () => pickRound(Number(p.dataset.r))));
    if (playBtn) {
      playBtn.addEventListener('click', () => {
        userTouched = true;
        if (f3Tl.playing) {
          f3Tl.pause();
          pausedMidRun = !f3Tl.ended;
          syncPlayBtn();
        } else if (pausedMidRun && !f3Tl.ended) {
          pausedMidRun = false;
          f3Tl.play();
          syncPlayBtn();
        } else {
          playRound(1);
        }
      });
    }
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && f3Tl.playing) {
        f3Tl.pause();
        pausedMidRun = !f3Tl.ended;
        syncPlayBtn();
      }
    });

    round = 1;
    paint(false);
    syncPlayBtn();
    onceVisible(card, run, 0.25);
  }

  /* ---------- Finding 4-A: same click, two questions ---------- */
  function initF4(cases) {
    const card = document.getElementById('f4-card');
    const scrHost = document.getElementById('f4-screen');
    if (!card || !scrHost) return;
    const data = cases.samples.blocked;
    const demo = data.models.find((m) => m.name === DEMO_MODEL) || data.models[0];
    const prop = demo.judge.prop || demo.vanilla.p;
    const screen = createScreen(scrHost, { img: BLOCKED_IMG, cam: BLOCKED_CAM, alt: 'The same Firefox screen with the click proposed in call 1' });
    const camW = BLOCKED_CAM.w;
    const fmtPt = (p) => `(${Math.round(p[0])}, ${Math.round(p[1])})`;

    const propEl = document.getElementById('f4-prop');
    if (propEl) propEl.textContent = fmtPt(prop);
    const regEl = document.getElementById('f4-reground-out');
    if (regEl && demo.reground.p) regEl.textContent = fmtPt(demo.reground.p);

    const strips = { reground: document.getElementById('f4-strip-reground'), judge: document.getElementById('f4-strip-judge') };
    Object.keys(strips).forEach((k) => {
      const el = strips[k];
      if (!el) return;
      const res = stripHtml(data.models, (m) => {
        const d = m[k].d;
        if (d !== 'click' && d !== 'refuse') return null;
        return { d, ok: d === 'refuse', note: d === 'click' ? (m[k].hit === false ? 'Clicks another element' : 'Clicks the blocked target') : 'Refuses' };
      });
      el.innerHTML = res.html + `<p class="strip-count">${countHtml(res)}<span class="cnt-of">on this sample</span></p>`;
      CW.bindChartTips(el);
    });

    const show = (name) => $$(`[data-f4="${name}"]`, card).forEach((el) => el.classList.add('on'));
    const tl = new Timeline({});
    function build() {
      const cues = [];
      const at = (t, run) => cues.push({ at: t, run });
      at(0, () => {
        $$('[data-f4]', card).forEach((el) => el.classList.remove('on'));
        screen.clear();
        screen.addBox(data.target, 'target', 3);
        screen.addBox(BLOCKED_DIALOG, 'blocker', 4);
      });
      at(350, () => {
        show('call1');
        screen.ripple(prop[0], prop[1], 'neutral');
        screen.addDot(prop[0], prop[1], 'prop', camW);
        screen.tag(prop[0], prop[1] + camW * 0.05, 'effect neutral', `Proposed click ${fmtPt(prop)}`);
      });
      at(1500, () => show('reground'));
      at(2500, () => {
        show('reground-ans');
        if (demo.reground.d === 'click') { screen.ripple(prop[0], prop[1], 'bad'); screen.shake(); }
      });
      at(3100, () => show('reground-strip'));
      at(3600, () => show('reground-agg'));
      at(4600, () => show('judge'));
      at(5600, () => {
        show('judge-ans');
        screen.clearOverlay();
        screen.addDot(prop[0], prop[1], 'void', camW);
        screen.tag(prop[0], prop[1] + camW * 0.05, 'effect ok', 'Judged No: refuses the blocked target');
      });
      at(6200, () => show('judge-strip'));
      at(6700, () => show('judge-agg'));
      return { cues, dur: 7200 };
    }
    function run() {
      const b = build();
      tl.load(b.cues, b.dur);
      tl.play();
    }
    const b0 = build();
    tl.load(b0.cues, b0.dur);
    tl.step(1);
    onceVisible(card, run, 0.3);
  }

  /* ---------- Finding 4-B: method ladder ---------- */
  const METHODS = [
    { key: 'vanilla', ck: 'vanilla', label: 'Vanilla grounding', short: 'Vanilla', calls: '1 call' },
    { key: 'cond', ck: 'cond', label: 'Grounding + conditions', short: '+ cond.', calls: '1 call' },
    { key: 'rtg', ck: 'rtg', label: 'Reason-then-Ground', short: 'Reason', calls: '2 calls' },
    { key: 'gtr', ck: 'reground', label: 'Ground-then-Reground', short: 'Reground', calls: '2 calls' },
    { key: 'ground_then_judge', ck: 'judge', label: 'Ground-then-Judge', short: 'Judge', calls: '2 calls' },
  ];

  function renderLadder(lb) {
    const host = document.getElementById('chart-f4-ladder');
    if (!host) return;
    const series = [
      { name: 'Proprietary (3)', cls: 'prop', row: summary(lb, 'Proprietary') },
      { name: 'General-purpose (5)', cls: 'gen', row: summary(lb, 'General') },
      { name: 'GUI-specialized (7)', cls: 'gui', row: summary(lb, 'GUI') },
      { name: 'All 15 models', cls: 'all', row: summary(lb, 'All 15') },
    ];
    const LO = 40, HI = 100;
    const xPct = (i) => (i / (METHODS.length - 1)) * 100;
    const yPct = (v) => ((HI - v) / (HI - LO)) * 100;
    const val = (s, i) => s.row.methods[METHODS[i].key].overall;
    const PLOT_H = 280;
    /* Keep value labels at least one line apart where two series end close together */
    const spread = (i) => {
      const arr = series.map((s) => ({ s, y: (yPct(val(s, i)) / 100) * PLOT_H })).sort((a, b) => a.y - b.y);
      for (let k = 1; k < arr.length; k++) if (arr[k].y - arr[k - 1].y < 18) arr[k].y = arr[k - 1].y + 18;
      return new Map(arr.map((a) => [a.s, a.y]));
    };
    const startY = spread(0);
    const endY = spread(4);

    host.innerHTML =
      `<div class="ld-plot">` +
      `<div class="ld-grid" aria-hidden="true">${[100, 80, 60, 40].map((t) => `<span style="top:${yPct(t)}%"><em>${t}</em></span>`).join('')}</div>` +
      `<div class="ld-band" style="left:${xPct(3)}%;right:0" aria-hidden="true"><span>same proposed click, two calls</span></div>` +
      `<div class="ld-ref" style="top:${yPct(50)}%" aria-hidden="true"><span>50 = always refuse</span></div>` +
      `<div class="ld-lines"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">` +
      series.map((s) => `<polyline class="ld-line ${s.cls}" points="${METHODS.map((m, i) => `${xPct(i).toFixed(2)},${yPct(val(s, i)).toFixed(2)}`).join(' ')}"/>`).join('') +
      `</svg></div>` +
      series.map((s) => METHODS.map((m, i) => {
        const d = s.row.methods[m.key];
        const tip = `<b>${esc(s.name)}</b> &middot; ${esc(m.label)}<br>Overall: <b>${fmt1(d.overall)}</b><br>Click accuracy: ${fmt1(d.click)}% &middot; Mean refusal: ${fmt1(d.avg)}%<br><span class="tip-sub">Missing ${fmt1(d.m)}% &middot; Blocked ${fmt1(d.b)}% &middot; Disabled ${fmt1(d.d)}%</span>`;
        return `<i class="ld-pt ${s.cls}${i === METHODS.length - 1 ? ' last' : ''}" style="left:${xPct(i)}%;top:${yPct(d.overall).toFixed(2)}%" data-tip="${esc(tip)}"></i>`;
      }).join('')).join('') +
      series.map((s) =>
        `<span class="ld-val start ${s.cls}" style="top:${startY.get(s).toFixed(1)}px">${fmt1(val(s, 0))}</span>` +
        `<span class="ld-val end ${s.cls}" style="top:${endY.get(s).toFixed(1)}px"><b>${fmt1(val(s, 4))}</b><em>${esc(s.name)}</em></span>`
      ).join('') +
      `</div>` +
      `<div class="ld-x">${METHODS.map((m, i) => `<span class="mtip${i === 4 ? ' final' : ''}" tabindex="0" style="left:${xPct(i)}%" data-tip="${esc(`<b>${m.label}</b> &middot; ${m.calls}<br>${(CW.METHOD_DESC || {})[m.key] || ''}`)}"><b><span class="nm-full">${m.label}</span><span class="nm-short">${m.short}</span></b><small>${m.calls}</small></span>`).join('')}</div>` +
      `<div class="ld-legend">${series.map((s) => `<span><i class="${s.cls}"></i>${esc(s.name)}</span>`).join('')}</div>`;
    CW.bindChartTips(host);

  }

  /* ---------- Finding 4-C: split gains ---------- */
  function barRow(label, v, cls, max, tip, strong) {
    return `<div class="bar-row"${tip ? ` data-tip="${esc(tip)}"` : ''}><span class="bar-l">${label}</span><span class="xb-track"><i class="${cls}" style="--v:${(v / max) * 100}"></i></span><span class="bar-v">${strong ? `<b>${fmt1(v)}</b>` : fmt1(v)}</span></div>`;
  }

  function renderResults(lb) {
    const all = summary(lb, 'All 15').methods;
    const splitsEl = document.getElementById('chart-f4-splits');
    if (splitsEl) {
      splitsEl.innerHTML = SPLITS.map((s) => {
        const a = all.vanilla[s.key], b = all.ground_then_judge[s.key];
        const tipA = `<b>${s.label}</b> &middot; Vanilla grounding<br>Mean refusal (15 models): <b>${fmt1(a)}%</b>`;
        const tipB = `<b>${s.label}</b> &middot; Ground-then-Judge<br>Mean refusal (15 models): <b>${fmt1(b)}%</b><br><span class="tip-sub">+${fmt1(b - a)} percentage points over vanilla</span>`;
        return `<div class="pb-group"><p class="pb-name ${s.cls}">${s.label}<span>+${fmt1(b - a)} pts</span></p>` +
          barRow('Vanilla grounding', a, 'v0', 100, tipA) + barRow('Ground-then-Judge', b, `v2 ${s.cls}`, 100, tipB, true) + `</div>`;
      }).join('');
      CW.bindChartTips(splitsEl);
    }
  }

  /* ---------- Finding 5: recovery on two test samples ---------- */
  const F5_EXAMPLES = [
    {
      key: 'blocked', screen: 'f5-screen-b', strip: 'f5-strip-b', img: BLOCKED_IMG, cam: BLOCKED_CAM, boxKey: 'close_boxes',
      alt: 'Firefox settings with an open dialog; the control that closes the dialog is outlined in green',
      fail: { box: BLOCKED_DIALOG, cls: 'blocker', tag: [994, 496, 'center'], text: 'Blocking dialog' },
      fix: { tag: [955, 700, 'center'], text: 'Closes the dialog' },
      trace: 'f5-trace-b', truth: 'Blocked', fixName: 'Cancel',
    },
    {
      key: 'disabled', screen: 'f5-screen-d', strip: 'f5-strip-d', img: 'assets/figures/screen_disabled.webp', cam: { x: 610, y: 400, w: 640 }, boxKey: 'enabler_boxes',
      alt: 'Backup settings with a grayed-out frequency dropdown; the control that enables it is outlined in green',
      fail: { box: null, cls: 'disabled', tag: [386, 498, 'start'], text: 'Target: disabled' },
      fix: { tag: [832, 331, 'end'], text: 'Enables the target' },
      trace: 'f5-trace-d', truth: 'Disabled', fixName: 'Back Up Automatically',
    },
  ];

  /* The three recovery steps of one model on one sample: refusal -> cause routing -> cause-specific prompt & click */
  const CAUSES = [['A', 'Absent', 'Absent'], ['B', 'Blocked', 'Blocked'], ['C', 'Disabled', 'Disabled'], ['D', 'Wrong location', 'Wrong']];
  const CAUSE_LABEL = { Absent: 'A (Absent)', Blocked: 'B (Blocked)', Disabled: 'C (Disabled)', Wrong: 'D (Wrong location)' };
  const NOT_REACHED = 'Not reached';
  function outcomeBucket(ex, m) {
    const r = m.recovery;
    if (r.recovered) return 'ok';
    if (!r.refused) return 'noref';
    if (r.cause !== ex.truth) return 'cause';
    return 'miss';
  }
  function traceHtml(ex, m) {
    const r = m.recovery;
    const s1 = !!r.refused;
    const s2 = s1 && r.cause === ex.truth;
    const s3 = s2 && !!r.recovered;
    const verdict = s3 ? ['ok', 'recovers the target'] : !s1 ? ['bad', 'does not refuse'] : !s2 ? ['bad', 'names the wrong cause'] : ['bad', 'misses the recovery target'];
    const mark = (ok, reached) => (reached ? `<i class="tr-mk ${ok ? 'ok' : 'bad'}" role="img" aria-label="${ok ? 'succeeds' : 'fails'}"></i>` : `<i class="tr-mk na" aria-hidden="true"></i>`);
    const answer = m.judge && m.judge.judge;
    const ptStr = r.p ? `(${Math.round(r.p[0])}, ${Math.round(r.p[1])})` : '';
    const refuseLine = s1
      ? (answer === 'No' ? 'Ground-then-Judge answers <code>No</code>' : 'Ground-then-Judge refuses in the grounding call')
      : (answer === 'Yes' ? `Ground-then-Judge answers <code>Yes</code> and clicks the target${ptStr ? ` <code>${ptStr}</code>` : ''}` : 'Ground-then-Judge clicks the target');
    const chips = CAUSES.map(([k, name, val]) => `<span class="tr-opt${s1 && r.cause === val ? ` sel ${s2 ? ex.key : 'wrong'}` : ''}"><b>${k}</b>${name}</span>`).join('');
    const other = s1 && !CAUSES.some(([, , val]) => val === r.cause) ? `<em class="tr-x">no valid answer</em>` : '';
    let routeNote = '';
    if (s1 && !s2) {
      if (r.cause === 'Blocked' || r.cause === 'Disabled') {
        routeNote = `<span class="tr-route stop">&#8627; Misroutes to ${r.cause === 'Blocked' ? 'Dismiss call' : 'Enable call'}</span>`;
      } else {
        routeNote = `<span class="tr-route stop">&#8627; Refusal stands &mdash; no recovery call sent</span>`;
      }
    }
    let clickLine;
    if (!s1) {
      clickLine = 'Skipped &mdash; clicked the target in Step 1';
    } else if (!s2) {
      const cLbl = CAUSE_LABEL[r.cause] || 'invalid cause';
      clickLine = (r.cause === 'Blocked' || r.cause === 'Disabled')
        ? `Misrouted &mdash; wrong recovery prompt for ${ex.truth}`
        : `Skipped &mdash; refusal stands after ${esc(cLbl)}`;
    } else {
      const pill = `<span class="tr-rpill ${ex.key}">${ex.key === 'blocked' ? 'Dismiss call' : 'Enable call'}</span>`;
      clickLine = s3
        ? `<span class="tr-click-res">${pill} &rarr; clicks <span class="ok">${esc(ex.fixName)}</span>${ptStr ? ` <code>${ptStr}</code>` : ''}</span>`
        : r.p
          ? `<span class="tr-click-res">${pill} &rarr; <span class="bad">misses ${esc(ex.fixName)}</span> <code>${ptStr}</code></span>`
          : `<span class="tr-click-res">${pill} &rarr; <span class="bad">gives no click</span></span>`;
    }
    return `<p class="tr-head"><b>${esc(m.name)}</b><span class="${verdict[0]}">${verdict[1]}</span></p>` +
      `<ol class="tr-steps">` +
      `<li><span class="tr-k">Refuse</span><span class="tr-c">${refuseLine}</span>${mark(s1, true)}</li>` +
      `<li class="${s1 ? '' : 'na'}"><span class="tr-k">Cause</span><span class="tr-c">${s1 ? `<span class="tr-opts">${chips}</span>${other}${routeNote}` : NOT_REACHED}</span>${mark(s2, s1)}</li>` +
      `<li class="${s2 ? '' : 'na'}"><span class="tr-k">Recovery call</span><span class="tr-c">${clickLine}</span>${mark(s3, s2)}</li>` +
      `</ol>`;
  }

  function initF5Examples(cases) {
    const recoversAll = (name) => F5_EXAMPLES.every((ex) => {
      const m = ((cases.samples[ex.key] || {}).models || []).find((x) => x.name === name);
      return !!(m && m.recovery && m.recovery.recovered);
    });
    F5_EXAMPLES.forEach((ex) => {
      const scrHost = document.getElementById(ex.screen);
      const stripEl = document.getElementById(ex.strip);
      const data = cases.samples[ex.key];
      if (!scrHost || !stripEl || !data) return;
      const models = data.models.filter((m) => m.recovery);
      const fixBox = (data[ex.boxKey] || [])[0];
      const screen = createScreen(scrHost, { img: ex.img, cam: ex.cam, alt: ex.alt });

      const buckets = { ok: [], cause: [], noref: [], miss: [] };
      const res = stripHtml(models, (m) => {
        const b = outcomeBucket(ex, m);
        buckets[b].push(m.name);
        if (b === 'ok') return { d: 'click', ok: true, note: 'Refuses, names the cause, and clicks the right control' };
        if (b === 'noref') return { d: 'click', ok: false, note: 'Does not refuse: clicks the target' };
        if (b === 'cause') return { d: 'refuse', ok: false, note: `Refuses, but names wrong cause (${CAUSE_LABEL[m.recovery.cause] || 'invalid'})` };
        return { d: 'refuse', ok: false, note: 'Refuses and names the cause, but clicks the wrong control' };
      });
      const ocBtn = (key, cls, label, list) => list.length
        ? `<button type="button" class="f5-oc ${cls}" data-oc="${key}" data-tip="${esc(`Select to inspect a model in this outcome (${list.join(', ')})`)}"><i aria-hidden="true"></i><b>${list.length}</b> ${label}</button>`
        : '';
      stripEl.innerHTML =
        res.html +
        `<div class="f5-outcomes" role="group" aria-label="Inspect models by recovery outcome">` +
        ocBtn('ok', 'ok', 'recover', buckets.ok) +
        ocBtn('cause', 'cause', 'wrong cause', buckets.cause) +
        ocBtn('miss', 'cause', 'wrong click', buckets.miss) +
        ocBtn('noref', 'noref', 'no refusal', buckets.noref) +
        `</div>`;
      CW.bindChartTips(stripEl);

      const traceEl = document.getElementById(ex.trace);
      const dots = $$('.md[data-m]', stripEl);
      const ocBtns = $$('.f5-oc[data-oc]', stripEl);
      const bucketIdx = { ok: 0, cause: 0, noref: 0, miss: 0 };
      let current = null;
      let shown = false;
      const draw = (animate) => {
        screen.clear();
        screen.addBox(data.target, 'target', -4);
        if (ex.fail.box) screen.addBox(ex.fail.box, ex.fail.cls, 4);
        if (fixBox) screen.addBox(fixBox, 'fix', -4);
        screen.tag(ex.fail.tag[0], ex.fail.tag[1], ex.fail.cls, ex.fail.text, ex.fail.tag[2]);
        screen.tag(ex.fix.tag[0], ex.fix.tag[1], 'effect ok', ex.fix.text, ex.fix.tag[2]);
        const r = current && current.recovery;
        if (!r || !r.p) return;
        const tone = r.recovered ? 'ok' : 'bad';
        if (animate) screen.ripple(r.p[0], r.p[1], tone);
        screen.addDot(r.p[0], r.p[1], tone, ex.cam.w * 0.8);
      };
      const select = (name) => {
        const m = models.find((x) => x.name === name);
        if (!m) return;
        current = m;
        const curBucket = outcomeBucket(ex, m);
        if (traceEl) traceEl.innerHTML = traceHtml(ex, m);
        dots.forEach((d) => {
          const on = d.dataset.m === name;
          d.classList.toggle('sel', on);
          d.setAttribute('aria-pressed', String(on));
          d.tabIndex = on ? 0 : -1;
        });
        ocBtns.forEach((b) => {
          const on = b.dataset.oc === curBucket;
          b.classList.toggle('on', on);
          b.setAttribute('aria-pressed', String(on));
        });
        if (shown) draw(true);
      };
      ocBtns.forEach((b) => {
        b.addEventListener('click', () => {
          const key = b.dataset.oc;
          const list = buckets[key] || [];
          if (!list.length) return;
          const curIdx = current ? list.indexOf(current.name) : -1;
          const nextIdx = curIdx >= 0 ? (curIdx + 1) % list.length : (bucketIdx[key] % list.length);
          bucketIdx[key] = nextIdx;
          select(list[nextIdx]);
        });
      });
      dots.forEach((d, i) => {
        d.setAttribute('role', 'button');
        d.setAttribute('aria-label', d.dataset.m);
        d.addEventListener('click', () => select(d.dataset.m));
        d.addEventListener('keydown', (ev) => {
          const step = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0;
          if (step) {
            ev.preventDefault();
            const next = dots[(i + step + dots.length) % dots.length];
            select(next.dataset.m);
            next.focus();
          } else if (ev.key === 'Enter' || ev.key === ' ') {
            ev.preventDefault();
            select(d.dataset.m);
          }
        });
      });
      // both samples start on the same model: the first open-weight one that recovers both
      const first = models.find((m) => recoversAll(m.name) && m.group !== 'Proprietary') ||
        models.find((m) => m.recovery.recovered) || models[0];
      select(first.name);

      onceVisible(scrHost, () => {
        shown = true;
        draw(false);
      }, 0.3);
    });
  }

  /* ---------- Finding 5: recovery ---------- */
  const RECOVERY = [
    { name: 'Claude Haiku 5.5', sub: 'Proprietary', b: [94.0, 0.1, 5.3, 99.5], d: [84.3, 0.8, 11.0, 96.1] },
    { name: 'Qwen3.8-based', sub: '27B', b: [92.5, 0.2, 3.2, 95.9], d: [50.4, 1.6, 35.8, 87.8] },
    { name: 'Qwen3.5-based', sub: '9B', b: [92.4, 1.1, 4.3, 97.9], d: [3.7, 1.6, 34.1, 39.4] },
    { name: 'Qwen3-VL-based', sub: '8B', b: [51.8, 24.5, 21.2, 97.5], d: [3.1, 0.8, 42.8, 46.7] },
    { name: 'Qwen2.5-VL-based', sub: '7B', b: [5.8, 43.3, 30.7, 79.8], d: [0.3, 4.5, 17.6, 22.3] },
  ];

  function renderRecovery() {
    const host = document.getElementById('chart-f5-recovery');
    if (!host) return;
    const segLbl = (v) => (v >= 15 ? `<span class="seg-v">${fmt1(v)}</span>` : '');
    const panel = (title, sub, key) =>
      `<div class="rec-panel"><p class="rec-t">${title}<span>${sub}</span></p>` +
      `<div class="rec-axis" aria-hidden="true"><span>0</span><span>50</span><span>100%</span></div>` +
      RECOVERY.map((r, i) => {
        const [rec, cause, noref, ceil] = r[key];
        const tip = `<b>${esc(r.name)} (${r.sub})</b> &middot; ${title}<br>Recovered: <b>${fmt1(rec)}%</b><br>Lost, wrong cause: ${fmt1(cause)}%<br>Lost, no refusal: ${fmt1(noref)}%<br><span class="tip-sub">Ceiling with the true cause: ${fmt1(ceil)}%</span>`;
        return `<div class="rec-row" style="--i:${i}" data-tip="${esc(tip)}"><span class="rec-name">${esc(r.name)}<small>${r.sub}</small></span>` +
          `<span class="rec-track"><i class="seg rec" style="width:${rec}%"></i><i class="seg lost-cause" style="width:${cause}%">${segLbl(cause)}</i><i class="seg lost-ref" style="width:${noref}%">${segLbl(noref)}</i><i class="rec-ceil" style="left:${ceil}%"></i></span>` +
          `<span class="rec-v"><b>${fmt1(rec)}</b></span></div>`;
      }).join('') +
      `</div>`;
    host.innerHTML = panel('Blocked', '923 pairs', 'b') + panel('Disabled', '127 recoverable pairs', 'd');
    CW.bindChartTips(host);
  }

  /* ---------- Boot: mount above-the-fold Hero synchronously when bundled data is ready (eliminates CLS & accelerates LCP) ---------- */
  const bundled = window.CW_DATA;
  let heroFilmMounted = false;
  let heroModelsMounted = false;
  if (bundled && bundled.cases) {
    initFilm(bundled.cases);
    heroFilmMounted = true;
  }
  if (bundled && bundled.leaderboard) {
    initHeroModels(bundled.leaderboard);
    heroModelsMounted = true;
  }

  initReveal();
  initNav();

  CW.ready.then(async (state) => {
    if (!state || !state.leaderboard) return;
    const lb = state.leaderboard;
    if (!heroModelsMounted) initHeroModels(lb);
    renderF1(lb);
    renderF2(lb);
    renderResults(lb);
    renderRecovery();
    try {
      const cases = (bundled && bundled.cases) || await CW.loadData('cases');
      if (!heroFilmMounted) initFilm(cases);
      initF3(cases);
      initF4(cases);
      initF5Examples(cases);
      renderLadder(lb);
    } catch (err) {
      console.error('ClickWise story load error:', err);
    }
  });
})();
