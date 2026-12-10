/* =====================================================================
 * index.js — core page behaviour (no dependencies, no paper content).
 *
 *   - Section navigation: built from <section id="..." data-nav="Label">
 *   - Scroll-spy: highlights the section currently in view
 *   - "More Works" dropdown
 *   - Copy-to-clipboard buttons: <button data-copy="#element-id">
 *   - Scroll-to-top button
 *   - Optional image/video carousel (only if bulma-carousel is loaded)
 * ===================================================================== */
(function () {
  'use strict';

  /* ---------- Section navigation + scroll-spy ---------- */
  function initSectionNav() {
    const nav = document.getElementById('section-nav');
    if (!nav) return;
    const sections = Array.from(document.querySelectorAll('section[id][data-nav]'));
    if (!sections.length) { nav.remove(); return; }

    const links = sections.map(function (sec) {
      const a = document.createElement('a');
      a.href = '#' + sec.id;
      a.textContent = sec.dataset.nav;
      nav.appendChild(a);
      return a;
    });

    if (!('IntersectionObserver' in window)) return;
    const visible = new Map();
    const observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { visible.set(e.target, e.isIntersecting); });
      // Active = last section (in document order) that intersects the band, so a tie at
      // a section boundary (e.g. right after a nav click lands exactly on the dividing
      // line) resolves to the section being navigated to, not the one above it.
      let idx = -1;
      sections.forEach(function (s, i) { if (visible.get(s)) idx = i; });
      links.forEach(function (a, i) { a.classList.toggle('is-active', i === idx); });
      if (idx >= 0) {
        const a = links[idx];
        // Keep the active link visible when the nav overflows horizontally.
        const left = a.offsetLeft - nav.offsetLeft;
        if (left < nav.scrollLeft || left + a.offsetWidth > nav.scrollLeft + nav.clientWidth) {
          nav.scrollTo({ left: left - 16, behavior: 'smooth' });
        }
      }
    }, { rootMargin: '-72px 0px -55% 0px' });
    sections.forEach(function (s) { observer.observe(s); });
  }

  /* ---------- More Works dropdown ---------- */
  function initMoreWorks() {
    const container = document.querySelector('.more-works-container');
    if (!container) return;
    const button = container.querySelector('.more-works-btn');
    const dropdown = container.querySelector('.more-works-dropdown');
    const closeBtn = container.querySelector('.close-btn');

    function setOpen(open) {
      dropdown.classList.toggle('show', open);
      button.classList.toggle('active', open);
      button.setAttribute('aria-expanded', String(open));
    }

    button.addEventListener('click', function (e) {
      e.stopPropagation();
      setOpen(!dropdown.classList.contains('show'));
    });
    if (closeBtn) closeBtn.addEventListener('click', function () { setOpen(false); });
    document.addEventListener('click', function (e) {
      if (!container.contains(e.target)) setOpen(false);
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') setOpen(false);
    });
  }

  /* ---------- Copy to clipboard (BibTeX etc.) ---------- */
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).catch(function () { return legacyCopy(text); });
    }
    return legacyCopy(text);
  }

  // Fallback for file:// pages, iframes and older browsers.
  function legacyCopy(text) {
    return new Promise(function (resolve, reject) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.left = '-9999px';
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy') ? resolve() : reject(new Error('copy failed')); }
      catch (err) { reject(err); }
      finally { document.body.removeChild(ta); }
    });
  }

  function initCopyButtons() {
    document.querySelectorAll('[data-copy]').forEach(function (btn) {
      const label = btn.querySelector('.copy-text');
      const original = label ? label.textContent : '';
      btn.addEventListener('click', function () {
        const target = document.querySelector(btn.dataset.copy);
        if (!target) return;
        copyText(target.textContent.trim()).then(function () {
          btn.classList.add('copied');
          if (label) label.textContent = 'Copied!';
        }).catch(function () {
          if (label) label.textContent = 'Press Ctrl+C';
        }).finally(function () {
          setTimeout(function () {
            btn.classList.remove('copied');
            if (label) label.textContent = original;
          }, 2000);
        });
      });
    });
  }

  /* ---------- Scroll to top ---------- */
  function initScrollTop() {
    const btn = document.querySelector('.scroll-to-top');
    if (!btn) return;
    btn.addEventListener('click', function () { window.scrollTo({ top: 0, behavior: 'smooth' }); });
    window.addEventListener('scroll', function () {
      btn.classList.toggle('visible', window.pageYOffset > 300);
    }, { passive: true });
  }

  /* ---------- Optional carousel (see docs/optional-blocks.md) ---------- */
  function initCarousels() {
    if (!window.bulmaCarousel || !document.querySelector('.carousel')) return;
    window.bulmaCarousel.attach('.carousel', {
      slidesToScroll: 1, slidesToShow: 1, loop: true, infinite: true,
      autoplay: true, autoplaySpeed: 5000,
    });
    // Play carousel videos only while visible.
    const videos = document.querySelectorAll('.results-carousel video');
    if (!videos.length || !('IntersectionObserver' in window)) return;
    const io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) e.target.play().catch(function () {});
        else e.target.pause();
      });
    }, { threshold: 0.5 });
    videos.forEach(function (v) { io.observe(v); });
  }

  function init() {
    initSectionNav();
    initMoreWorks();
    initCopyButtons();
    initScrollTop();
    initCarousels();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
