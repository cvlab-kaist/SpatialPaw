// =============================================================================
// SpatialPaw — Project Page Behavior
// - Reading progress bar (top of viewport)
// - Scroll-spy sidebar active-link highlight
// - IntersectionObserver fade-in for figures / sections
// - Click-to-zoom lightbox for content figures
// - Copy-to-clipboard for BibTeX
// =============================================================================

(function(){
  'use strict';

  // ---------- Reading-progress bar ----------
  const progress = document.getElementById('progress-bar');
  function updateProgress(){
    const doc = document.documentElement;
    const total = doc.scrollHeight - doc.clientHeight;
    if(total <= 0){ progress.style.width = '0%'; return; }
    const pct = Math.min(100, (window.scrollY / total) * 100);
    progress.style.width = pct.toFixed(1) + '%';
  }
  document.addEventListener('scroll', updateProgress, { passive: true });
  window.addEventListener('resize', updateProgress);
  updateProgress();

  // ---------- Backdrop crop (preview: ?bg=full|center|snow|snowtree|sky|tree) ----------
  const bgParam = new URLSearchParams(location.search).get('bg');
  if(bgParam) document.documentElement.dataset.bg = bgParam;

  // ---------- Sidebar scroll-spy ----------
  const navLinks = Array.from(document.querySelectorAll('.sidebar-nav .nav-link'));
  const navMap = new Map();   // section id → nav-link element
  navLinks.forEach(a => {
    const id = a.getAttribute('href').replace('#','');
    navMap.set(id, a);
  });
  const sections = Array.from(
    new Set(
      navLinks
        .map(a => document.getElementById(a.getAttribute('href').replace('#','')))
        .filter(Boolean)
    )
  );

  function setActive(id){
    navLinks.forEach(a => a.classList.remove('active'));
    if(id && navMap.has(id)){
      const link = navMap.get(id);
      link.classList.add('active');
      const cur = document.querySelector('.mnav-current');
      if(cur) cur.textContent = link.dataset.short || link.textContent;
    }
  }

  // Phone menu: the section bar opens and closes the list of sections
  const sidebarEl = document.querySelector('.sidebar');
  const mnavToggle = document.querySelector('.mnav-toggle');
  const setMenu = open => {
    if(!sidebarEl || !mnavToggle) return;
    sidebarEl.classList.toggle('is-open', open);
    mnavToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  };
  if(mnavToggle) mnavToggle.addEventListener('click', () => setMenu(!sidebarEl.classList.contains('is-open')));
  navLinks.forEach(a => a.addEventListener('click', () => setMenu(false)));
  document.addEventListener('keydown', e => { if(e.key === 'Escape') setMenu(false); });
  document.addEventListener('click', e => { if(sidebarEl && !sidebarEl.contains(e.target)) setMenu(false); });

  // IntersectionObserver — track the topmost section in view
  const spyObserver = new IntersectionObserver((entries) => {
    // When we're scrolled near the very top, always show Overview as active
    // (the hero's top edge sits in the observer's negative top-margin band, so
    // it may not fire — fall back to "near top" detection here).
    if(window.scrollY < 80 && sections.length){
      setActive(sections[0].id);
      return;
    }
    const visible = entries
      .filter(e => e.isIntersecting)
      .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
    if(visible.length){
      setActive(visible[0].target.id);
    }
  }, { rootMargin: '-30% 0px -55% 0px', threshold: 0 });
  sections.forEach(s => spyObserver.observe(s));

  // Also re-check on every scroll (cheap) so the near-top → Overview rule
  // fires immediately when the user scrolls all the way back up.
  document.addEventListener('scroll', () => {
    if(window.scrollY < 80 && sections.length){
      setActive(sections[0].id);
    }
  }, { passive: true });

  // Initial active: first observed target
  if(sections.length) setActive(sections[0].id);

  // ---------- Fade-in on scroll ----------
  const fadeTargets = document.querySelectorAll(
    '.figure-wide, .figure-medium, .num-item, .stat-card, .table-wrap, .tldr'
  );
  const fadeObserver = new IntersectionObserver((entries) => {
    entries.forEach(e => {
      if(e.isIntersecting){
        e.target.classList.add('fade-in');
        fadeObserver.unobserve(e.target);
      }
    });
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.05 });
  fadeTargets.forEach(t => fadeObserver.observe(t));

  // ---------- Figure image-error state ----------
  // If a content figure's image fails to load, swap it for a friendly
  // fallback (line icon + "Figure unavailable") instead of a blank/collapsed box.
  function markFigureError(img){
    if(img.dataset.errored) return;
    img.dataset.errored = '1';
    const fallback = document.createElement('div');
    fallback.className = 'figure-error';
    fallback.setAttribute('role', 'img');
    fallback.setAttribute('aria-label', img.alt ? ('Figure unavailable: ' + img.alt) : 'Figure unavailable');
    fallback.innerHTML =
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" ' +
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<rect x="3" y="3" width="18" height="18" rx="2"></rect>' +
        '<circle cx="9" cy="9" r="1.4"></circle>' +
        '<path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"></path>' +
        '<line x1="3" y1="3" x2="21" y2="21"></line>' +
      '</svg>' +
      '<span>Figure unavailable</span>';
    img.replaceWith(fallback);
  }
  const figImgs = document.querySelectorAll('.figure-wide img, .figure-medium img');
  figImgs.forEach(img => {
    img.addEventListener('error', () => markFigureError(img));
    // Catch images that already failed before this script ran (cached errors)
    if(img.complete && img.naturalWidth === 0 && img.getAttribute('src')){
      markFigureError(img);
    }
  });

  // ---------- Figure lightbox (click any content figure to enlarge) ----------
  // Click an image to enlarge it as a centered overlay. Click the overlay,
  // press Escape, or click the close button to dismiss.
  const zoomImgs = document.querySelectorAll('.figure-wide img, .figure-medium img');
  if(zoomImgs.length){
    const overlay = document.createElement('div');
    overlay.className = 'lightbox-overlay';
    overlay.setAttribute('aria-hidden', 'true');
    overlay.innerHTML = '<img alt="" /><button class="lightbox-close" aria-label="Close enlarged image">&times;</button>';
    document.body.appendChild(overlay);
    const lbImg   = overlay.querySelector('img');
    const lbClose = overlay.querySelector('.lightbox-close');

    function openLightbox(srcUrl, altText, detailedTable){
      lbImg.src = srcUrl;
      lbImg.alt = altText || '';
      overlay.classList.toggle('lightbox-overlay--table', Boolean(detailedTable));
      if(detailedTable) overlay.style.setProperty('--lightbox-table-width', detailedTable + 'px');
      overlay.scrollTop = 0;
      overlay.scrollLeft = 0;
      overlay.classList.add('visible');
      overlay.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';
    }
    function closeLightbox(){
      overlay.classList.remove('visible');
      overlay.classList.remove('lightbox-overlay--table');
      overlay.style.removeProperty('--lightbox-table-width');
      overlay.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = '';
    }

    zoomImgs.forEach(img => {
      img.classList.add('lightbox-trigger');
      img.setAttribute('role', 'button');
      img.setAttribute('tabindex', '0');
      img.addEventListener('click', () => openLightbox(img.currentSrc || img.src, img.alt,
        img.classList.contains('image-table-media') ? Number(img.getAttribute('width')) || img.naturalWidth : 0));
      img.addEventListener('keydown', (e) => {
        if(e.key === 'Enter' || e.key === ' '){
          e.preventDefault();
          openLightbox(img.currentSrc || img.src, img.alt,
            img.classList.contains('image-table-media') ? Number(img.getAttribute('width')) || img.naturalWidth : 0);
        }
      });
    });

    // Dismiss: click anywhere on overlay, close button, or Escape key
    overlay.addEventListener('click', (e) => {
      if(e.target === lbImg) return;   // ignore clicks on the image itself
      closeLightbox();
    });
    lbClose.addEventListener('click', closeLightbox);
    document.addEventListener('keydown', (e) => {
      if(e.key === 'Escape' && overlay.classList.contains('visible')) closeLightbox();
    });
  }

  // ---------- Teaser video chapters ----------
  const teaser = document.getElementById('teaser-video');
  const chapterBtns = Array.from(document.querySelectorAll('.video-chapter'));
  if(teaser && chapterBtns.length){
    let wholeFile = null;
    const jump = t => {
      if(teaser.readyState === 0){
        teaser.addEventListener('loadedmetadata', () => jump(t), { once:true });
        teaser.load();
        return;
      }
      const s = teaser.seekable;
      if(s.length && s.end(s.length - 1) >= t){
        teaser.currentTime = t;
        teaser.play();
        return;
      }
      // Server without HTTP Range support (seeking snaps back to 0): load the whole file once.
      wholeFile = wholeFile || fetch(teaser.currentSrc, { cache:'no-store' }).then(r => r.blob()).then(blob => new Promise(done => {
        teaser.addEventListener('loadedmetadata', done, { once:true });
        teaser.src = URL.createObjectURL(blob);
      }));
      wholeFile.then(() => { teaser.currentTime = t; teaser.play(); });
    };
    chapterBtns.forEach(btn => {
      btn.addEventListener('click', () => jump(Number(btn.dataset.time)));
    });
    teaser.addEventListener('timeupdate', () => {
      let active = 0;
      chapterBtns.forEach((btn, i) => {
        if(teaser.currentTime >= Number(btn.dataset.time)) active = i;
      });
      chapterBtns.forEach((btn, i) => btn.classList.toggle('is-active', i === active));
    });

    // Timeline bar: hover previews the frame at that moment (sprite of one frame per 2 s), click jumps.
    const scrub = document.getElementById('teaser-scrub');
    if(scrub){
      const fill = scrub.querySelector('.video-scrub-fill');
      const preview = scrub.querySelector('.video-scrub-preview');
      const frame = scrub.querySelector('.video-scrub-frame');
      const label = scrub.querySelector('.video-scrub-label');
      const duration = () => teaser.duration || Number(scrub.dataset.duration);
      const chapters = chapterBtns.map(btn => ({
        time: Number(btn.dataset.time),
        title: btn.querySelector('.video-chapter-title').textContent
      }));
      chapters.slice(1).forEach(c => {
        const tick = document.createElement('span');
        tick.className = 'video-scrub-tick';
        tick.style.left = (100 * c.time / duration()) + '%';
        scrub.appendChild(tick);
      });
      const timeAt = e => {
        const box = scrub.getBoundingClientRect();
        return Math.min(Math.max((e.clientX - box.left) / box.width, 0), 1) * duration();
      };
      scrub.addEventListener('mousemove', e => {
        const t = timeAt(e);
        const index = Math.min(Math.floor(t / 2), 117);
        frame.style.backgroundPosition = (-160 * (index % 10)) + 'px ' + (-101 * Math.floor(index / 10)) + 'px';
        const chapter = chapters.filter(c => c.time <= t).pop() || chapters[0];
        const sec = Math.floor(t);
        label.textContent = Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0') + ' ' + chapter.title;
        const half = 80, width = scrub.clientWidth;
        preview.style.left = Math.min(Math.max(t / duration() * width, half), width - half) + 'px';
        preview.hidden = false;
      });
      scrub.addEventListener('mouseleave', () => { preview.hidden = true; });
      scrub.addEventListener('click', e => jump(timeAt(e)));
      teaser.addEventListener('timeupdate', () => {
        fill.style.width = (100 * teaser.currentTime / duration()) + '%';
      });
    }
  }

  // ---------- Dot-driven slider ----------
  document.querySelectorAll('.slider').forEach(root => {
    const track = root.querySelector('.slider-track');
    const dots = Array.from(root.querySelectorAll('.slider-dot'));
    const slides = Array.from(track.children);
    slides.forEach((sl, k) => sl.classList.toggle('is-active', k === 0));
    dots.forEach((dot, i) => {
      dot.addEventListener('click', () => {
        track.style.transform = 'translateX(' + (-100 * i) + '%)';
        slides.forEach((sl, k) => sl.classList.toggle('is-active', k === i));
        dots.forEach((d, k) => {
          d.classList.toggle('is-active', k === i);
          d.setAttribute('aria-current', k === i ? 'true' : 'false');
        });
      });
    });
  });

  // ---------- Live trace replay: fit the frame to its content, speed picker, restart ----------
  document.querySelectorAll('.trace-frame').forEach(frame => {
    const base = parseFloat(frame.dataset.baseSpeed) || 1;
    const fig = frame.closest('figure');
    const chips = Array.from(fig.querySelectorAll('.speed-chip[data-speed]'));
    const restart = fig.querySelector('[data-restart]');
    let speed = 1;
    const inner = () => { try{ return frame.contentWindow; } catch(e){ return null; } };
    const apply = () => { const w = inner(); if(w && w.__setSpeed) w.__setSpeed(base * speed); };
    const box = frame.parentElement;
    const fit = () => {
      const avail = box.clientWidth; if(!avail) return;
      const design = avail >= 560 ? 1720 : 820;   // below 560px the replay stacks its two lanes
      const k = avail / design;
      frame.style.width = design + 'px';
      frame.style.transform = 'scale(' + k + ')';
      const w = inner(); const wrap = w && w.document && w.document.querySelector('.wrap');
      const h = wrap ? Math.ceil(wrap.getBoundingClientRect().bottom) : 836;
      frame.style.height = h + 'px';
      box.style.height = Math.ceil(h * k) + 'px';
    };
    const ready = () => {
      apply(); fit();
      const w = inner();
      if(w && w.document && 'ResizeObserver' in window) new ResizeObserver(fit).observe(w.document.querySelector('.wrap'));
      if(w && w.document && w.document.fonts) w.document.fonts.ready.then(fit);
    };
    fit();
    frame.addEventListener('load', ready);
    const w0 = inner();
    if(w0 && w0.document && w0.document.readyState === 'complete' && w0.__setSpeed) ready();
    window.addEventListener('resize', fit);
    chips.forEach(chip => {
      chip.addEventListener('click', () => {
        speed = parseFloat(chip.dataset.speed) || 1;
        apply();
        chips.forEach(c => {
          c.classList.toggle('is-active', c === chip);
          c.setAttribute('aria-pressed', c === chip ? 'true' : 'false');
        });
      });
    });
    if(restart) restart.addEventListener('click', () => { const w = inner(); if(w && w.__restart) w.__restart(); });
  });

  // ---------- Accuracy tables: pick one backbone, or stack several, and colour the ranks ----------
  // Each table with a picker works on its own. Groups sit in the table in order of model size, so any
  // picked set is shown smallest first. data-rank="all" ranks every row shown in that table,
  // data-rank="group" ranks within each backbone. Cells with a dagger (trained on that benchmark) are not ranked.
  const rankRows = rows => {
    const cols = 8;
    const cellsOf = tr => { const tds = Array.from(tr.children).filter(td => td.tagName === 'TD' && !td.hasAttribute('colspan')); return tds.length >= cols ? tds.slice(-cols) : null; };
    for(let k = 0; k < cols; k++){
      const entries = [];
      rows.forEach(tr => {
        const cells = cellsOf(tr); if(!cells) return;
        const td = cells[k]; if(td.querySelector('sup')) return;
        const v = parseFloat(td.textContent); if(!isNaN(v)) entries.push([v, td]);
      });
      const top = Array.from(new Set(entries.map(e => e[0]))).sort((x, y) => y - x).slice(0, 3);
      entries.forEach(([v, td]) => { const r = top.indexOf(v); if(r >= 0) td.classList.add('rank-' + (r + 1)); });
    }
  };
  document.querySelectorAll('table[data-rank]').forEach(table => {
    const chips = Array.from(table.querySelectorAll('.backbone-chip'));
    const groups = Array.from(table.querySelectorAll('.backbone-group'));
    const compareBtn = table.querySelector('.backbone-compare');
    const rank = () => {
      table.querySelectorAll('td.rank-1, td.rank-2, td.rank-3').forEach(td => td.classList.remove('rank-1', 'rank-2', 'rank-3'));
      if(table.dataset.rank === 'group'){
        table.querySelectorAll('tbody.backbone-group:not([hidden])').forEach(g => rankRows(Array.from(g.querySelectorAll(':scope > tr'))));
      } else {
        rankRows(Array.from(table.querySelectorAll('tbody:not([hidden]) > tr')).filter(tr => !tr.classList.contains('row-picker')));
      }
    };
    if(!chips.length || !compareBtn){ rank(); return; }
    let comparing = false;
    let picked = chips.filter(c => c.classList.contains('is-active')).map(c => c.dataset.backbone);
    const render = () => {
      chips.forEach(c => {
        const on = picked.includes(c.dataset.backbone);
        c.classList.toggle('is-active', on);
        c.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      groups.forEach(g => { g.hidden = !picked.includes(g.dataset.backbone); });
      compareBtn.classList.toggle('is-active', comparing);
      compareBtn.setAttribute('aria-pressed', comparing ? 'true' : 'false');
      rank();
    };
    chips.forEach(chip => {
      chip.addEventListener('click', () => {
        const id = chip.dataset.backbone;
        if(!comparing){ picked = [id]; }
        else if(picked.includes(id)){ if(picked.length > 1) picked = picked.filter(p => p !== id); }
        else { picked.push(id); }
        render();
      });
    });
    compareBtn.addEventListener('click', () => {
      comparing = !comparing;
      if(!comparing) picked = picked.slice(-1);
      render();
    });
    render();
  });

  // ---------- Architecture figure: a stage card keeps its part of the diagram in colour ----------
  // Rectangles are [x, y, w, h] in the diagram's own layout units (1692.7 x 678.4), measured from the slide.
  const archFigure = document.getElementById('arch-figure');
  if(archFigure){
    const AW = 1692.69, AH = 678.375;
    const ARCH_REGIONS = {
      1: [[8, 120, 408, 316], [117, 436, 252, 216], [226, 92, 804, 36], [955, 8, 134, 50], [980, 126, 78, 255]],
      2: [[430, 118, 250, 200], [408, 150, 300, 236], [430, 356, 460, 232], [884, 386, 104, 192], [955, 8, 134, 50], [980, 381, 78, 210]],
      3: [[1058, 0, 634.69, 664], [708, 594, 352, 72]],
    };
    const hi = archFigure.querySelector('.arch-hi');
    const maskFor = rects => {
      const pct = v => (v * 100).toFixed(3) + '%';
      const img = [], size = [], pos = [];
      rects.forEach(([x, y, w, h]) => {
        const fw = w / AW, fh = h / AH;
        img.push('linear-gradient(#000, #000)');
        size.push(pct(fw) + ' ' + pct(fh));
        pos.push(pct(fw >= 1 ? 0 : (x / AW) / (1 - fw)) + ' ' + pct(fh >= 1 ? 0 : (y / AH) / (1 - fh)));
      });
      return { img: img.join(', '), size: size.join(', '), pos: pos.join(', ') };
    };
    // Phones: zoom the diagram into the stage's bounding box inside the taller pinned frame.
    const archImgs = Array.from(archFigure.querySelectorAll('.arch-stack img'));
    const archStack = archFigure.querySelector('.arch-stack');
    const zoomTo = stage => {
      if(!window.matchMedia('(max-width:768px)').matches){ archImgs.forEach(im => { im.style.transform = ''; }); return; }
      const cw = archStack.clientWidth, ch = archStack.clientHeight;
      const k = cw / AW;                                   // layout units to pixels at scale 1
      const rects = ARCH_REGIONS[stage];
      let s = 1, tx = 0, ty = (ch - AH * k) / 2;           // no stage: whole diagram, centred
      if(rects){
        const x0 = Math.min(...rects.map(r => r[0])), y0 = Math.min(...rects.map(r => r[1]));
        const x1 = Math.max(...rects.map(r => r[0] + r[2])), y1 = Math.max(...rects.map(r => r[1] + r[3]));
        const bw = (x1 - x0) * k, bh = (y1 - y0) * k;
        s = Math.min(cw / bw, ch / bh) * 0.97;
        tx = (cw - bw * s) / 2 - x0 * k * s;
        ty = (ch - bh * s) / 2 - y0 * k * s;
        tx = Math.min(0, Math.max(cw - cw * s, tx));       // never show empty space at the sides
      }
      archImgs.forEach(im => { im.style.transform = 'translate(' + tx.toFixed(1) + 'px,' + ty.toFixed(1) + 'px) scale(' + s.toFixed(3) + ')'; });
    };
    const show = stage => {
      zoomTo(stage);
      const rects = ARCH_REGIONS[stage];
      if(!rects){ archFigure.classList.remove('is-focus'); return; }
      const m = maskFor(rects);
      hi.style.webkitMaskImage = m.img; hi.style.maskImage = m.img;
      hi.style.webkitMaskSize = m.size; hi.style.maskSize = m.size;
      hi.style.webkitMaskPosition = m.pos; hi.style.maskPosition = m.pos;
      archFigure.classList.add('is-focus');
    };
    const stageCards = Array.from(document.querySelectorAll('.stage-card[data-stage]'));
    const phone = window.matchMedia('(max-width:768px)');
    stageCards.forEach(card => {
      const on = () => { if(!phone.matches) show(card.dataset.stage); };
      const off = () => { if(!phone.matches) show(null); };
      card.addEventListener('mouseenter', on);
      card.addEventListener('mouseleave', off);
      card.addEventListener('focus', on);
      card.addEventListener('blur', off);
    });
    // Phones: the diagram is pinned under the section bar, so the stage follows the card being read.
    let archTick = false;
    const followScroll = () => {
      archTick = false;
      if(!phone.matches){ stageCards.forEach(c => c.classList.remove('is-current')); return; }
      const fig = archFigure.getBoundingClientRect();
      const line = fig.bottom + 24;   // just under the pinned diagram
      let current = null;
      if(fig.bottom > 0 && fig.top < window.innerHeight * 0.6){
        stageCards.forEach(card => { const r = card.getBoundingClientRect(); if(r.top <= line + window.innerHeight * 0.25 && r.bottom > line) current = card; });
      }
      stageCards.forEach(card => card.classList.toggle('is-current', card === current));
      archDots.forEach(d => d.classList.toggle('is-current', Boolean(current) && d.dataset.stage === current.dataset.stage));
      show(current ? current.dataset.stage : null);
    };
    // Swiping the pinned diagram sideways, or tapping a dot, scrolls the page to that stage's card.
    const archDots = Array.from(archFigure.querySelectorAll('.arch-dots button'));
    const goToStage = n => {
      const card = stageCards.find(c => c.dataset.stage === String(n));
      if(!card) return;
      const under = 54 + archFigure.getBoundingClientRect().height + 14;   // just below the pinned diagram
      window.scrollTo({ top: window.scrollY + card.getBoundingClientRect().top - under, behavior: 'smooth' });
    };
    const currentStage = () => { const cur = stageCards.find(c => c.classList.contains('is-current')); return cur ? Number(cur.dataset.stage) : 0; };
    archDots.forEach(d => d.addEventListener('click', () => goToStage(d.dataset.stage)));
    let swipe = null;
    archFigure.addEventListener('touchstart', e => { if(phone.matches && e.touches.length === 1) swipe = { x: e.touches[0].clientX, y: e.touches[0].clientY }; }, { passive: true });
    archFigure.addEventListener('touchend', e => {
      if(!swipe) return;
      const t = e.changedTouches[0], dx = t.clientX - swipe.x, dy = t.clientY - swipe.y;
      swipe = null;
      if(Math.abs(dx) < 36 || Math.abs(dx) < Math.abs(dy) * 1.3) return;
      const now = currentStage();
      const next = dx < 0 ? Math.min(stageCards.length, now + 1) : Math.max(1, (now || 1) - 1);
      if(next !== now) goToStage(next);
    }, { passive: true });
    const queueFollow = () => { if(!archTick){ archTick = true; requestAnimationFrame(followScroll); } };
    document.addEventListener('scroll', queueFollow, { passive: true });
    window.addEventListener('resize', queueFollow);
    queueFollow();
  }

  // ---------- Small-model charts on phones: swipe through the cards, dots show which one ----------
  document.querySelectorAll('.ch-trio').forEach(trio => {
    const dotsWrap = trio.parentElement.querySelector('.ch-dots');
    if(!dotsWrap) return;
    const cells = Array.from(trio.children), dots = Array.from(dotsWrap.children);
    const mark = () => {
      const mid = trio.scrollLeft + trio.clientWidth / 2;
      let best = 0, bd = Infinity;
      cells.forEach((c, k) => { const d = Math.abs(c.offsetLeft + c.offsetWidth / 2 - mid); if(d < bd){ bd = d; best = k; } });
      dots.forEach((d, k) => d.classList.toggle('is-current', k === best));
    };
    let tick = false;
    trio.addEventListener('scroll', () => { if(!tick){ tick = true; requestAnimationFrame(() => { tick = false; mark(); }); } }, { passive: true });
    dots.forEach((d, k) => d.addEventListener('click', () => {
      const c = cells[k];
      trio.scrollTo({ left: c.offsetLeft - (trio.clientWidth - c.offsetWidth) / 2, behavior: 'smooth' });
    }));
    mark();
  });

  // ---------- Paw print trail behind the cursor ----------
  // One print per 56px of travel (so faster movement drops them faster), alternating
  // left and right of the path, at most five on screen, oldest fading out first.
  if(!window.matchMedia('(prefers-reduced-motion: reduce)').matches){
    const pawPrints = [];
    let lastPaw = null, pawSide = 1;
    const dropPaw = (x, y, ux, uy) => {
      const print = document.createElement('span');
      print.className = 'paw-print';
      print.style.left = (x - uy * 9 * pawSide) + 'px';
      print.style.top = (y + ux * 9 * pawSide) + 'px';
      // Lay the print on the ground: turn it to the walking direction first, then flatten it as the snow surface
      // is seen from above at an angle, so it reads as pressed into the backdrop rather than facing the screen.
      print.style.transform = 'scaleY(0.74) rotate(' + (Math.atan2(uy, ux) * 180 / Math.PI + 90).toFixed(1) + 'deg)';
      print.addEventListener('animationend', () => {
        print.remove();
        pawPrints.splice(pawPrints.indexOf(print), 1);
      });
      document.body.appendChild(print);
      pawPrints.push(print);
      if(pawPrints.length > 9) pawPrints.shift().remove();
      pawSide = -pawSide;
    };
    const stepPaw = (x, y) => {
      if(!lastPaw){ lastPaw = { x, y }; return; }
      const dx = x - lastPaw.x, dy = y - lastPaw.y;
      const dist = Math.hypot(dx, dy);
      if(dist < 56) return;
      // A fast move or scroll can cover several steps at once: fill in the last five.
      const ux = dx / dist, uy = dy / dist;
      const steps = Math.floor(dist / 56);
      for(let k = Math.max(1, steps - 4); k <= steps; k++){
        dropPaw(lastPaw.x + ux * 56 * k, lastPaw.y + uy * 56 * k, ux, uy);
      }
      lastPaw = { x: lastPaw.x + ux * 56 * steps, y: lastPaw.y + uy * 56 * steps };
    };
    // Scrolling moves the page under a still cursor, so it leaves prints too.
    let pawClient = null;
    document.addEventListener('mousemove', e => {
      pawClient = { x:e.clientX, y:e.clientY };
      stepPaw(e.pageX, e.pageY);
    });
    window.addEventListener('scroll', () => {
      if(pawClient) stepPaw(pawClient.x + window.scrollX, pawClient.y + window.scrollY);
    }, { passive:true });
  }

  // ---------- Text graph animation: the frame tells the page how tall it is ----------
  window.addEventListener('message', e => {
    const h = e.data && e.data.textgraphHeight;
    if(!h) return;
    document.querySelectorAll('.tg-frame').forEach(f => { if(f.contentWindow === e.source) f.style.height = (h + 2) + 'px'; });
  });

  // ---------- Paw cursor curls its toes while clicking ----------
  new Image().src = 'assets/paw-cursor-press.png';   // preload so the swap never flickers
  let pawPressedAt = 0;
  document.addEventListener('mousedown', () => {
    pawPressedAt = Date.now();
    document.documentElement.classList.add('paw-press');
  });
  const releasePaw = () => {
    // keep the curled paw visible for at least 140ms so a quick click still shows it
    const wait = Math.max(0, 140 - (Date.now() - pawPressedAt));
    setTimeout(() => document.documentElement.classList.remove('paw-press'), wait);
  };
  document.addEventListener('mouseup', releasePaw);
  window.addEventListener('blur', releasePaw);

  // ---------- Copy BibTeX ----------
  const copyBtn = document.getElementById('copy-bib');
  if(copyBtn){
    copyBtn.addEventListener('click', () => {
      const code = copyBtn.parentElement.querySelector('code');
      if(!code) return;
      const text = code.textContent.trim();
      const done = () => {
        copyBtn.classList.add('copied');
        copyBtn.textContent = 'Copied!';
        setTimeout(() => {
          copyBtn.classList.remove('copied');
          copyBtn.textContent = 'Copy';
        }, 1600);
      };
      // Help-not-blame: if copying is blocked, tell the user how to do it manually.
      const fail = () => {
        copyBtn.textContent = 'Press ⌘/Ctrl+C';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 2200);
      };
      const legacyCopy = () => {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'absolute';
        ta.style.left = '-9999px';
        document.body.appendChild(ta);
        ta.select();
        let ok = false;
        try{ ok = document.execCommand('copy'); } catch(e){ ok = false; }
        document.body.removeChild(ta);
        ok ? done() : fail();
      };
      if(navigator.clipboard && navigator.clipboard.writeText){
        navigator.clipboard.writeText(text).then(done).catch(legacyCopy);
      } else {
        legacyCopy();
      }
    });
  }
})();
